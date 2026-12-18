"""Compare FMM GMRES with the same dense-reference inlet probe and RHS."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import bempp_cl.api as api
from mpi4py import MPI
import numpy as np
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.distributed_dense import gather_vector, owned_slice
from helpers.distributed_gmres import distributed_gmres


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', type=Path, required=True)
    parser.add_argument('--dense', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('kifmm', 'exafmm'), required=True)
    parser.add_argument('--nodes', type=int, required=True)
    parser.add_argument('--ncrit', type=int, default=100)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    hosts = set(comm.allgather(MPI.Get_processor_name()))
    if comm.size != args.nodes or len(hosts) != args.nodes:
        raise RuntimeError(f'Expected one rank per node, got {comm.size} ranks on {hosts}')
    if comm.size > 1 and args.backend != 'kifmm':
        raise RuntimeError('Native distributed tree requires KiFMM')
    with np.load(args.mesh) as mesh:
        grid = api.Grid(mesh['vertices'], mesh['elements'], domain_indices=mesh['domains'])
    with np.load(args.dense) as dense:
        reference = dense['B_k'].copy()
    p2 = api.function_space(grid, 'P', 2, scatter=False)
    p4 = api.function_space(grid, 'P', 4, scatter=False)
    n2, n4 = p2.global_dof_count, p4.global_dof_count
    r2, r4 = (owned_slice(n, comm.size, comm.rank) for n in (n2, n4))
    rng = np.random.default_rng(14)
    x = (rng.standard_normal(n4)+1j*rng.standard_normal(n4))/np.sqrt(2*n4)
    params = api.DefaultParameters()
    params.quadrature.regular = params.quadrature.singular = 8
    params.fmm.backend = args.backend
    params.fmm.expansion_order = 10
    params.fmm.ncrit = args.ncrit
    ops = api.operators.boundary.helmholtz
    identity = api.operators.boundary.sparse.identity
    options = dict(assembler='fmm', parameters=params)
    k = 11.05

    def report(**row):
        peak = comm.allreduce(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, op=MPI.MAX)
        if comm.rank == 0:
            row.update(backend=args.backend, nodes=args.nodes, ranks=comm.size, p4=n4,
                       triangles=grid.number_of_elements, kappa=k, order=10,
                       ncrit=args.ncrit if comm.size == 1 else None, peakGiBPerRank=peak)
            line = json.dumps(row)
            print(line, flush=True)
            with args.output.open('a') as f:
                f.write(line+'\n')

    def timed(fn):
        comm.Barrier()
        start = perf_counter()
        result = fn()
        return result, comm.allreduce(perf_counter()-start, op=MPI.MAX)

    m2 = identity(p2,p2,p2,parameters=params).weak_form().to_sparse()
    solve = splu(m2.tocsc().astype(complex)).solve
    mass = identity(p4,p4,p4,parameters=params).weak_form().to_sparse().tocsr()[r4]
    mixed = identity(p2,p2,p4,parameters=params).weak_form().to_sparse().tocsr()[r4]
    with ExitStack() as stack:
        s = ops.single_layer(p4,p2,p2,1j*k,**options)
        h = ops.hypersingular(p2,p2,p2,k,**options)
        kp = ops.adjoint_double_layer(p4,p4,p4,k,**options)
        comm.Barrier()
        start = perf_counter()
        if comm.size == 1:
            s_action, h_action, kp_action = (op.weak_form().__matmul__ for op in (s,h,kp))
        else:
            from bempp_cl.api.fmm.distributed_helmholtz import DistributedHelmholtzSession
            from bempp_cl.api.fmm.distributed_sik import DistributedSik
            from bempp_cl.api.fmm.partitioned_corrections import partitioned_singular_descriptor
            from bempp_cl.api.fmm.fmm_assembler import create_evaluator
            session = stack.enter_context(DistributedHelmholtzSession(comm,grid,k,params))
            sik = stack.enter_context(DistributedSik(comm,s))
            s_action = sik.matvec
            def evaluator(op):
                return create_evaluator(partitioned_singular_descriptor(comm,op),session,
                                        op.domain,op.dual_to_range,params)
            h_action, kp_action = evaluator(h), evaluator(kp)
        report(stage='setup', seconds=comm.allreduce(perf_counter()-start,op=MPI.MAX))

        def action(local):
            global_x = gather_vector(comm,local,n4)
            s_values = gather_vector(comm,s_action(local),n2)
            h_values = solve(h_action(solve(s_values)))
            return 1j*(0.5*(mass@global_x)-kp_action(global_x)[r4])+mixed@h_values

        for repeat in range(4):
            result, secs = timed(lambda: action(x[r4]))
            full = gather_vector(comm,result,n4)
            report(stage='matvec',repeat=repeat,seconds=secs,
                   relativeDenseDifference=float(np.linalg.norm(full-reference)/np.linalg.norm(reference)))
        rhs = reference[r4]
        result, secs = timed(lambda: distributed_gmres(comm,action,rhs,rtol=1e-6,restart=300,max_cycles=10))
        solution = gather_vector(comm,result.local_solution,n4)
        error = np.linalg.norm(solution-x)/np.linalg.norm(x)
        report(stage='gmres',seconds=secs,iterations=result.iterations,converged=bool(result.converged),
               relativeResidual=result.relative_residual,relativeSolutionError=float(error))
        if comm.rank == 0:
            np.savez(args.output.with_suffix('.npz'),solution=solution,probeAction=full)


if __name__ == '__main__':
    main()
