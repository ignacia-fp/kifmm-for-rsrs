#!/usr/bin/env bash
#MSUB -r inlet-operator-bench
#MSUB -A gen18004
#MSUB -q rome
#MSUB -n 1
#MSUB -N 1
#MSUB -c 32
#MSUB -T 21600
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
OUT="$ROOT/../pollution-output/inlet-operator-benchmark"
mkdir -p "$OUT"
OUT=$(mktemp -d "$OUT/run.XXXXXX")
cd "$OUT"
echo "host=$(hostname -s) results=$OUT/results.jsonl"
python -u - "$ROOT/src/pollution-exps/3D/airplane/qo_computation.py" <<'PY'
import gc
import json
import os
from pathlib import Path
import resource
import runpy
import sys
from time import perf_counter

import bempp_cl.api as api
from bempp_cl.api.fmm.kifmm import KifmmInterface
from bempp_cl.api.fmm.exafmm import ExafmmInterface
from bempp_cl.api.fmm.fmm_assembler import _FMM_CACHE
import numpy as np
from scipy.sparse.linalg import splu

k = float(os.environ["POLLUTION_BENCH_KAPPA"])
tol = float(os.environ.get("POLLUTION_ACCURACY_TOL", "1e-5"))
saved = os.environ.get("POLLUTION_BENCH_MESH")
if saved:
    with np.load(saved) as data:
        grid = api.Grid(data["vertices"], data["elements"], domain_indices=data["domains"])
    with Path(saved).with_name("profile.jsonl").open() as log:
        h = next(row["h"] for row in map(json.loads, log) if row["stage"] == "spaces")
else:
    driver = runpy.run_path(sys.argv[1])
    mesh_k = float(os.environ.get("POLLUTION_MESH_KAPPA", str(k)))
    mesh = driver["build_engine_inlet_grid_for_h"](api, 2*np.pi/(0.85*mesh_k*3))
    grid, h = mesh["grid"], mesh["h"]
p2 = api.function_space(grid, "P", 2, scatter=False)
p4 = api.function_space(grid, "P", 4, scatter=False)
points = grid.map_to_point_cloud(8, precision="double")
rng = np.random.default_rng(14)
x = (rng.standard_normal(p4.global_dof_count) + 1j*rng.standard_normal(p4.global_dof_count))/np.sqrt(2*p4.global_dof_count)
z = (rng.standard_normal(p2.global_dof_count) + 1j*rng.standard_normal(p2.global_dof_count))/np.sqrt(2*p2.global_dof_count)
charges = p4.map_to_points(8) @ x
indices = np.sort(np.random.default_rng(2026).choice(len(points), min(96, len(points)), replace=False))

def report(**row):
    row.update(kappa=k, triangles=grid.number_of_elements, ppwl=2*np.pi/(k*h),
               p2=p2.global_dof_count, p4=p4.global_dof_count, points=len(points),
               peakGiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    line = json.dumps(row)
    print(line, flush=True)
    with Path("results.jsonl").open("a") as log:
        log.write(line + "\n")

def direct(mode):
    alpha = 1j*k if mode == "helmholtz" else -k
    result = np.zeros((len(indices), 4), dtype=complex)
    for i, index in enumerate(indices):
        delta = points[index] - points
        r = np.linalg.norm(delta, axis=1)
        valid = r > 0
        r = r[valid]
        terms = charges[valid]*np.exp(alpha*r)/(4*np.pi*r)
        result[i, 0] = terms.sum()
        result[i, 1:] = (delta[valid]*(terms*(alpha*r-1)/r**2)[:, None]).sum(axis=0)
    return result

truth = {mode: direct(mode) for mode in ("helmholtz", "modified_helmholtz")}
orders = {}
for backend, cls in (("kifmm", KifmmInterface), ("exafmm", ExafmmInterface)):
    for mode in truth:
        for order in (6, 8, 10, 12, 14, 16, 18):
            print(f"Calibrating {backend} {mode} p={order}", flush=True)
            interface = cls(points, points, mode, wavenumber=k, expansion_order=order,
                            ncrit=api.GLOBAL_PARAMETERS.fmm.ncrit)
            if backend == "exafmm" and mode == "modified_helmholtz":
                re = interface.evaluate(np.ascontiguousarray(charges.real), False)[indices].copy()
                im = interface.evaluate(np.ascontiguousarray(charges.imag), False)[indices].copy()
                result = re + 1j*im
            else:
                result = interface.evaluate(charges, False)[indices]
            errors = [float(np.linalg.norm((result-truth[mode])[:, cols])/np.linalg.norm(truth[mode][:, cols]))
                      for cols in (slice(0, 1), slice(1, 4))]
            report(stage="accuracy", backend=backend, kernel=mode, order=order,
                   potentialError=errors[0], gradientError=errors[1], tolerance=tol)
            del interface
            gc.collect()
            if max(errors) <= tol:
                orders[backend, mode] = order
                break
        if (backend, mode) not in orders:
            raise RuntimeError(f"No {backend} {mode} order met {tol:g}; no unmatched timing comparison")

ops = api.operators.boundary.helmholtz
identity = api.operators.boundary.sparse.identity
mass = identity(p4, p4, p4).weak_form().to_sparse()
mixed = identity(p2, p2, p4).weak_form().to_sparse()
m2 = identity(p2, p2, p2).weak_form().to_sparse()
solve_mass = splu(m2.tocsc().astype(complex)).solve
outputs = {}
for backend in ("kifmm", "exafmm"):
    params = {}
    for mode in truth:
        p = api.DefaultParameters()
        p.fmm.backend = backend
        p.fmm.expansion_order = orders[backend, mode]
        p.quadrature.regular = p.quadrature.singular = 8
        params[mode] = dict(assembler="fmm", parameters=p)
    helm, mod = params["helmholtz"], params["modified_helmholtz"]
    operators = {}
    definitions = (("S_k", ops.single_layer, p4, p4, k, helm, x),
                   ("S_ik", ops.single_layer, p4, p2, 1j*k, mod, x),
                   ("K_k", ops.double_layer, p4, p4, k, helm, x),
                   ("Kp_k", ops.adjoint_double_layer, p4, p4, k, helm, x),
                   ("H_k", ops.hypersingular, p2, p2, k, helm, z))
    for name, factory, trial, test, wave, opts, vec in definitions:
        print(f"Assembling {backend} {name}", flush=True)
        start = perf_counter()
        op = factory(trial, test, test, wave, **opts).weak_form()
        report(stage="setup", backend=backend, operator=name, seconds=perf_counter()-start,
               order=opts["parameters"].fmm.expansion_order)
        operators[name] = op
        # Time interface calls in a warmed application without changing the operator.
        calls = []
        replacements = []
        for interface in _FMM_CACHE.values():
            old = interface.evaluate
            def wrapped(*args, _old=old, **kwargs):
                start = perf_counter()
                result = _old(*args, **kwargs)
                calls.append(perf_counter()-start)
                return result
            interface.evaluate = wrapped
            replacements.append((interface, old))
        try:
            for repeat in range(3):
                calls.clear()
                start = perf_counter()
                result = op @ vec
                elapsed = perf_counter()-start
                report(stage="matvec", backend=backend, operator=name, repeat=repeat,
                       seconds=elapsed, interfaceSeconds=sum(calls), interfaceCalls=len(calls),
                       order=opts["parameters"].fmm.expansion_order)
        finally:
            for interface, old in replacements:
                interface.evaluate = old
        outputs[backend, name] = result.copy()
    for repeat in range(3):
        start = perf_counter()
        result = 1j*(0.5*(mass@x)-operators["Kp_k"]@x) + mixed@solve_mass(operators["H_k"]@solve_mass(operators["S_ik"]@x))
        report(stage="matvec", backend=backend, operator="B_k", repeat=repeat, seconds=perf_counter()-start,
               helmholtzOrder=orders[backend,"helmholtz"], modifiedOrder=orders[backend,"modified_helmholtz"])
    outputs[backend,"B_k"] = result.copy()
    del operators, op, replacements, interface, old
    _FMM_CACHE.clear()
    gc.collect()
for name in ("S_k", "S_ik", "K_k", "Kp_k", "H_k", "B_k"):
    a, b = outputs["kifmm",name], outputs["exafmm",name]
    report(stage="operator_agreement", operator=name, relativeDifference=float(np.linalg.norm(a-b)/np.linalg.norm(b)))
np.savez("operator-probes.npz", **{f"{backend}_{name}": values for (backend,name), values in outputs.items()})
PY
