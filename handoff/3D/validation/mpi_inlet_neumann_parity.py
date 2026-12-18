"""Compare regularized inlet Neumann actions and solutions across MPI ranks."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import runpy
import sys
from time import perf_counter

from mpi4py import MPI
import bempp_cl.api as api
import numpy as np
from scipy.sparse.linalg import splu

from bempp_cl.api.fmm.distributed_helmholtz import DistributedHelmholtzSession
from bempp_cl.api.fmm.distributed_sik import DistributedSik, _partition
from bempp_cl.api.fmm.fmm_assembler import (
    _get_wavenumber, create_evaluator, get_fmm_interface, get_mode_from_operator_identifier,
)
from bempp_cl.api.fmm.partitioned_corrections import partitioned_singular_descriptor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from helpers.distributed_gmres import distributed_gmres
from inlet_matvec_profile import MatvecProfile


def compare(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--kappa", type=float, default=11.05)
    parser.add_argument("--h", type=float, default=0.5)
    parser.add_argument("--mesh-from", type=Path,
                        help="Read mesh arrays from an existing benchmark snapshot.")
    parser.add_argument("--space", choices=("both", "DP0", "P4"), default="both")
    parser.add_argument("--matvec-repeats", type=int, default=0,
                        help="Time this many warmed weak matvecs and skip GMRES.")
    parser.add_argument("--profile-matvec", action="store_true",
                        help="Report timings from the slowest rank for each warm sample.")
    parser.add_argument("--compare-l2l", action="store_true",
                        help="Alternate legacy and fixed-width L2L on the same MPI tree.")
    parser.add_argument("--require-nodes", type=int, choices=(1, 2),
                        help="Fail if the ranks are not on this many distinct hosts.")
    parser.add_argument("--strong-form", action="store_true",
                        help="Solve the mass-inverted system and check the original weak residual.")
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    assert comm.size in (1, 2)
    hosts = sorted(set(comm.allgather(MPI.Get_processor_name())))
    if args.matvec_repeats < 0:
        parser.error("--matvec-repeats must be nonnegative")
    if args.compare_l2l and (comm.size != 2 or not args.profile_matvec or not args.matvec_repeats):
        parser.error("--compare-l2l requires two ranks, profiling, and repeat timings")
    if args.require_nodes is not None and len(hosts) != args.require_nodes:
        raise RuntimeError(f"Expected {args.require_nodes} nodes, found {hosts}")
    mesh = None
    if comm.rank == 0:
        if args.mesh_from is not None:
            with np.load(args.mesh_from) as snapshot:
                mesh = tuple(snapshot[key] for key in ("vertices", "elements", "domains"))
        elif comm.size == 1:
            driver = runpy.run_path(str(ROOT / "airplane/qo_computation.py"))
            grid = driver["build_engine_inlet_grid_for_h"](api, args.h)["grid"]
            mesh = grid.vertices, grid.elements, grid.domain_indices
        else:
            with np.load(args.baseline) as baseline:
                mesh = tuple(baseline[key] for key in ("vertices", "elements", "domains"))
                if args.kappa != float(baseline["kappa"]):
                    raise ValueError("The baseline must use the same kappa.")
                if args.strong_form != bool(baseline.get("strongForm", False)):
                    raise ValueError("The baseline must use the same solve form.")
    vertices, elements, domains = comm.bcast(mesh, root=0)
    grid = api.Grid(vertices, elements, domain_indices=domains)
    x = api.function_space(grid, "DP", 0, scatter=False)
    p2 = api.function_space(grid, "P", 2, scatter=False)
    p4 = api.function_space(grid, "P", 4, scatter=False)
    parameters = api.DefaultParameters()
    parameters.quadrature.regular = parameters.quadrature.singular = 8
    parameters.fmm.backend = "kifmm"
    parameters.fmm.expansion_order = 10
    parameters.fmm.ncrit = 80
    k = args.kappa
    helmholtz = api.operators.boundary.helmholtz
    identity = api.operators.boundary.sparse.identity
    options = dict(assembler="fmm", parameters=parameters)
    mass_p2 = identity(p2, p2, p2, parameters=parameters).weak_form().to_sparse()
    solve_mass = splu(mass_p2.tocsc().astype(np.complex128)).solve
    profile = MatvecProfile() if args.profile_matvec else None
    action_comm = profile.communicator(comm) if profile else comm
    if profile:
        solve_mass = profile.wrap("gram", solve_mass)
    print(f"rank={comm.rank}/{comm.size} triangles={x.global_dof_count} "
          f"P2={p2.global_dof_count} P4={p4.global_dof_count}", flush=True)
    data = {}
    with ExitStack() as stack:
        if comm.size == 2:
            session = stack.enter_context(DistributedHelmholtzSession(action_comm, grid, k, parameters))
            if profile:
                profile.instrument_distributed(session)
            def evaluator(op):
                descriptor = partitioned_singular_descriptor(action_comm, op)
                if profile:
                    descriptor = profile.descriptor(descriptor)
                return create_evaluator(descriptor, session, op.domain, op.dual_to_range, parameters)
        elif profile:
            serial_instrumented = set()

            def evaluator(op):
                mode = get_mode_from_operator_identifier(op.descriptor.identifier)
                wavenumber = _get_wavenumber(mode, op.descriptor.options)
                interface = get_fmm_interface(op.domain, op.dual_to_range, mode, wavenumber,
                                              parameters, backend="kifmm")
                if interface not in serial_instrumented:
                    profile.instrument_serial(interface)
                    serial_instrumented.add(interface)
                return create_evaluator(profile.descriptor(op.descriptor), interface,
                                        op.domain, op.dual_to_range, parameters)
        else:
            def evaluator(op):
                return op.weak_form().__matmul__
        hyp = evaluator(helmholtz.hypersingular(p2, p2, p2, k, **options))
        for name, space in (("DP0", x), ("P4", p4)):
            if args.space not in ("both", name):
                continue
            with ExitStack() as solve_stack:
                n = space.global_dof_count
                owned = _partition(n, comm.size, comm.rank)
                slp = helmholtz.single_layer(space, p2, p2, 1j * k, **options)
                if profile and comm.size == 1:
                    sik_action = evaluator(slp)
                else:
                    sik = solve_stack.enter_context(DistributedSik(action_comm, slp))
                    if profile:
                        profile.instrument_distributed(sik)
                    sik_action = sik.matvec
                kp = evaluator(helmholtz.adjoint_double_layer(space, space, space, k, **options))
                full_mass = identity(space, space, space, parameters=parameters).weak_form().to_sparse()
                mass = full_mass.tocsr()[owned]
                mixed = identity(p2, p2, space, parameters=parameters).weak_form().to_sparse().tocsr()[owned]

                def matvec(local):
                    global_values = np.concatenate(action_comm.allgather(local))
                    if profile:
                        sik_local = profile.call("Sik", sik_action, local)
                        sik_values = np.concatenate(action_comm.allgather(sik_local))
                        regularized = solve_mass(profile.call("Hk", hyp, solve_mass(sik_values)))
                        jump = profile.call("Kp", kp, global_values)
                    else:
                        sik_values = np.concatenate(action_comm.allgather(sik_action(local)))
                        regularized = solve_mass(hyp(solve_mass(sik_values)))
                        jump = kp(global_values)
                    return 1j * (0.5 * (mass @ global_values) - jump[owned]) + mixed @ regularized

                rng = np.random.default_rng(14)
                probe = rng.standard_normal(n) + 1j * rng.standard_normal(n)
                data[f"{name}_action"] = np.concatenate(comm.allgather(matvec(probe[owned])))
                if args.matvec_repeats:
                    if comm.size == 2:
                        with np.load(args.baseline) as baseline:
                            error = compare(data[f"{name}_action"], baseline[f"{name}_action"])
                        if comm.rank == 0:
                            print(f"{name}: action parity={error:.8e}", flush=True)
                        assert error < 1e-6
                    times = []
                    modes = ("legacy", "tail") if args.compare_l2l else ("tail",)
                    samples = {mode: [] for mode in modes}
                    if args.compare_l2l:
                        profile.legacy_l2l = True
                        old_action = np.concatenate(comm.allgather(matvec(probe[owned])))
                        difference = compare(old_action, data[f"{name}_action"])
                        if comm.rank == 0:
                            print(f"{name}: L2L batching parity={difference:.8e}", flush=True)
                        assert difference < 1e-12
                    schedule = [(repeat, mode) for repeat in range(args.matvec_repeats)
                                for mode in (modes if repeat % 2 == 0 else modes[::-1])]
                    for repeat, mode in schedule:
                        if profile:
                            profile.legacy_l2l = mode == "legacy"
                        comm.Barrier()
                        if profile:
                            profile.times.clear()
                            profile.native_calls.clear()
                        start = perf_counter()
                        matvec(probe[owned])
                        elapsed = perf_counter() - start
                        if profile:
                            rows = comm.gather((elapsed, dict(profile.times), list(profile.native_calls)), root=0)
                            if comm.rank == 0:
                                slow_rank, (total, stages, _) = max(enumerate(rows), key=lambda x: x[1][0])
                                print("PROFILE " + json.dumps(dict(space=name, repeat=repeat + 1,
                                      rank=slow_rank, total=total, stages=stages, mode=mode,
                                      native_hk=[row[2] for row in rows])), flush=True)
                                if args.compare_l2l and any(len(row[2]) != 6 for row in rows):
                                    comm.Abort(1)
                            times.append(comm.allreduce(elapsed, op=MPI.MAX))
                        else:
                            times.append(comm.allreduce(elapsed, op=MPI.MAX))
                        samples[mode].append(times[-1])
                        if comm.rank == 0:
                            print(f"{name}: warm matvec {repeat + 1}/{args.matvec_repeats}: "
                                  f"{times[-1]:.6f}s", flush=True)
                    if comm.rank == 0:
                        for mode, timings in samples.items():
                            print(f"{name}: nodes={len(hosts)} ranks={comm.size} hosts={','.join(hosts)} "
                                  f"batching={mode} repeats={len(timings)} "
                                  f"medianSeconds={np.median(timings):.8f} "
                                  f"timesSeconds={','.join(f'{t:.8f}' for t in timings)}", flush=True)
                        if comm.size == 1:
                            np.savez(args.baseline, vertices=vertices, elements=elements, domains=domains,
                                     kappa=k, strongForm=args.strong_form, **data)
                    continue
                driver = runpy.run_path(str(ROOT / "airplane/qo_computation.py"))
                rhs_fun = driver["build_incident_rhs_grid_function"](
                    api, space, k, np.array([1.88, 0.0, 0.0]), "dipole", 1.0,
                    np.array([1.0, 0.0, 0.0]), "neumann",
                )
                rhs = rhs_fun.projections(space)
                if comm.rank == 0:
                    print(f"checking {name} GMRES", flush=True)
                solve_action, solve_rhs = matvec, rhs[owned]
                if args.strong_form:
                    solve_gram = splu(full_mass.tocsc().astype(np.complex128)).solve

                    def solve_action(local):
                        return solve_gram(np.concatenate(comm.allgather(matvec(local))))[owned]

                    solve_rhs = solve_gram(rhs.astype(np.complex128))[owned]
                tolerance = 1e-8 if args.strong_form else 1e-6
                result = distributed_gmres(comm, solve_action, solve_rhs, rtol=tolerance, restart=100, max_cycles=5)
                weak_residual = np.concatenate(comm.allgather(matvec(result.local_solution))) - rhs
                weak_relative = np.linalg.norm(weak_residual) / np.linalg.norm(rhs)
                data[f"{name}_solution"] = np.concatenate(comm.allgather(result.local_solution))
                if comm.rank == 0:
                    print(f"{name}: converged={result.converged} iterations={result.iterations} "
                          f"solveResidual={result.relative_residual:.8e} weakResidual={weak_relative:.8e}",
                          flush=True)
                assert result.converged and weak_relative <= 1e-6
                if comm.size == 1:
                    np.savez(args.baseline, vertices=vertices, elements=elements, domains=domains,
                             kappa=k, strongForm=args.strong_form, **data)
                if comm.size == 2:
                    with np.load(args.baseline) as baseline:
                        action_error = compare(data[f"{name}_action"], baseline[f"{name}_action"])
                        solution_error = compare(data[f"{name}_solution"], baseline[f"{name}_solution"])
                    if comm.rank == 0:
                        print(f"{name}: action parity={action_error:.8e} solution parity={solution_error:.8e}",
                              flush=True)
                    assert action_error < 1e-6 and solution_error < 1e-4


if __name__ == "__main__":
    main()
