"""Validate row-distributed Galerkin assembly, and time the inlet operators."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import bempp_cl.api as api
import numpy as np
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.distributed_dense import assemble_rows, gather_vector, owned_slice
from helpers.distributed_gmres import distributed_gmres


def operators(grid, k, parameters):
    p2 = api.function_space(grid, "P", 2, scatter=False)
    p4 = api.function_space(grid, "P", 4, scatter=False)
    ops = api.operators.boundary.helmholtz
    options = dict(assembler="dense", parameters=parameters, device_interface="numba")
    return p2, p4, {
        "S_k": ops.single_layer(p4, p4, p4, k, **options),
        "S_ik": ops.single_layer(p4, p2, p2, 1j*k, **options),
        "K_k": ops.double_layer(p4, p4, p4, k, **options),
        "Kp_k": ops.adjoint_double_layer(p4, p4, p4, k, **options),
        "H_k": ops.hypersingular(p2, p2, p2, k, **options),
    }


def local_validation():
    """Test each disjoint row interval against ordinary dense assembly."""
    params = api.DefaultParameters()
    params.quadrature.regular = params.quadrature.singular = 8
    grid = api.shapes.regular_sphere(0)
    _, _, ops = operators(grid, 4.0, params)
    for name, op in ops.items():
        full = op.weak_form().to_dense()
        from bempp_cl.core.dense_assembler import assemble_dense
        direct = assemble_dense(op.domain, op.dual_to_range, params, op.descriptor, "numba")
        np.testing.assert_allclose(direct, full, rtol=2e-10, atol=2e-12)
        for rank in range(2):
            rows = owned_slice(full.shape[0], 2, rank)
            block = assemble_rows(op, rows, params)
            np.testing.assert_allclose(block, full[rows], rtol=2e-10, atol=2e-12)
        print(f"{name}: both row blocks agree with serial dense assembly", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-validation", action="store_true")
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--kappa", type=float, default=11.05)
    parser.add_argument("--quadrature", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-nodes", type=int)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--gmres", action="store_true")
    parser.add_argument("--validate", action="store_true", help="Compare small blocks with full serial matrices")
    args = parser.parse_args()
    if args.local_validation:
        local_validation()
        return
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    hosts = sorted(set(comm.allgather(MPI.Get_processor_name())))
    if args.require_nodes and len(hosts) != args.require_nodes:
        raise RuntimeError(f"Expected {args.require_nodes} nodes, got {hosts}")
    with np.load(args.mesh) as mesh:
        grid = api.Grid(mesh["vertices"], mesh["elements"], domain_indices=mesh["domains"])
    params = api.DefaultParameters()
    params.quadrature.regular = params.quadrature.singular = args.quadrature
    p2, p4, ops = operators(grid, args.kappa, params)
    n2, n4 = p2.global_dof_count, p4.global_dof_count
    r2, r4 = (owned_slice(n, comm.size, comm.rank) for n in (n2, n4))
    rng = np.random.default_rng(14)
    x = (rng.standard_normal(n4) + 1j*rng.standard_normal(n4))/np.sqrt(2*n4)
    z = (rng.standard_normal(n2) + 1j*rng.standard_normal(n2))/np.sqrt(2*n2)

    def report(**row):
        peak = comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, op=MPI.MAX)
        if comm.rank == 0:
            row.update(kappa=args.kappa, triangles=grid.number_of_elements, p2=n2, p4=n4,
                       ranks=comm.size, nodes=len(hosts), peakGiBPerRank=peak)
            line = json.dumps(row)
            print(line, flush=True)
            with args.output.open("a") as log:
                log.write(line+"\n")

    def timed(fn):
        comm.Barrier()
        start = perf_counter()
        result = fn()
        return result, comm.allreduce(perf_counter()-start, op=MPI.MAX)

    blocks, outputs = {}, {}
    for name, op in ops.items():
        rows = r2 if name in ("S_ik", "H_k") else r4
        vec = z if name == "H_k" else x
        if comm.rank == 0:
            print(f"Assembling {name} on {comm.size} ranks", flush=True)
        block, secs = timed(lambda: assemble_rows(op, rows, params))
        report(stage="setup", operator=name, seconds=secs,
               matrixGiB=comm.allreduce(block.nbytes)/2**30)
        if args.validate:
            serial = op.weak_form().to_dense()
            np.testing.assert_allclose(block, serial[rows], rtol=2e-10, atol=2e-12)
            del serial
        owned_input = r2 if name == "H_k" else r4
        for repeat in range(args.repeats):
            y, secs = timed(lambda: block @ gather_vector(comm, vec[owned_input], vec.size))
            report(stage="matvec", operator=name, repeat=repeat, seconds=secs)
        outputs[name] = gather_vector(comm, y, op.dual_to_range.global_dof_count)
        if name in ("H_k", "S_ik", "Kp_k"):
            blocks[name] = block
        del block

    identity = api.operators.boundary.sparse.identity
    m2 = identity(p2, p2, p2, parameters=params).weak_form().to_sparse()
    solve = splu(m2.tocsc().astype(complex)).solve
    mass = identity(p4, p4, p4, parameters=params).weak_form().to_sparse().tocsr()[r4]
    mixed = identity(p2, p2, p4, parameters=params).weak_form().to_sparse().tocsr()[r4]

    def action(local):
        global_x = gather_vector(comm, local, n4)
        s = solve(gather_vector(comm, blocks["S_ik"] @ global_x, n2))
        h = solve(gather_vector(comm, blocks["H_k"] @ s, n2))
        return 1j*(0.5*(mass @ global_x)-blocks["Kp_k"] @ global_x)+mixed @ h

    for repeat in range(args.repeats):
        rhs, secs = timed(lambda: action(x[r4]))
        report(stage="matvec", operator="B_k", repeat=repeat, seconds=secs)
    outputs["B_k"] = gather_vector(comm, rhs, n4)
    if args.gmres:
        result, secs = timed(lambda: distributed_gmres(comm, action, rhs, rtol=1e-6, restart=300, max_cycles=10))
        error = np.sqrt(comm.allreduce(float(np.linalg.norm(result.local_solution-x[r4])**2))) / np.linalg.norm(x)
        report(stage="gmres", seconds=secs, iterations=result.iterations, converged=bool(result.converged),
               relativeResidual=result.relative_residual, relativeSolutionError=error)
    if comm.rank == 0:
        np.savez(args.output.with_suffix(".npz"), **outputs)


if __name__ == "__main__":
    main()
