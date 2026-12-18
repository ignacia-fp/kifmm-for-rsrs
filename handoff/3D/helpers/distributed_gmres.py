"""Unpreconditioned restarted GMRES on MPI-partitioned coefficient vectors."""

from dataclasses import dataclass

import numpy as np


@dataclass
class GmresResult:
    local_solution: np.ndarray
    converged: bool
    iterations: int
    relative_residual: float


def distributed_gmres(comm, matvec, local_rhs, *, rtol=1e-6, restart=100, max_cycles=10):
    """Solve Ax=b, with each rank owning a disjoint block of x and b.

    All ranks call this routine with the same solver settings. The collective
    matvec receives the local coefficient block and returns the local rows of
    the original weak operator. The solver never gathers the global vector.
    """
    if restart < 1 or max_cycles < 1 or not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("Expected positive iteration limits and 0 < rtol < 1.")
    rhs = np.asarray(local_rhs, dtype=np.complex128).reshape(-1)
    solution = np.zeros_like(rhs)
    global_size = comm.allreduce(rhs.size)
    restart = min(restart, global_size)

    def norm(values):
        return np.sqrt(comm.allreduce(float(np.vdot(values, values).real)))

    rhs_norm = norm(rhs)
    if not np.isfinite(rhs_norm):
        raise ValueError("The global right-hand-side norm must be finite.")
    if rhs_norm == 0:
        return GmresResult(solution, True, 0, 0.0)

    residual = rhs.copy()
    residual_norm = rhs_norm
    iterations = 0
    for _ in range(max_cycles):
        basis = np.empty((rhs.size, restart + 1), dtype=np.complex128, order="F")
        hessenberg = np.zeros((restart + 1, restart), dtype=np.complex128)
        target = np.zeros(restart + 1, dtype=np.complex128)
        target[0] = residual_norm
        basis[:, 0] = residual / residual_norm
        for j in range(restart):
            action = np.array(matvec(basis[:, j]), dtype=np.complex128, copy=True)
            active = basis[:, : j + 1]
            # Two collective orthogonalization passes limit loss of orthogonality.
            for _ in range(2):
                local_products = active.conj().T @ action
                products = np.empty_like(local_products)
                comm.Allreduce(local_products, products)
                hessenberg[: j + 1, j] += products
                action -= active @ products
            next_norm = norm(action)
            hessenberg[j + 1, j] = next_norm
            small_system = hessenberg[: j + 2, : j + 1]
            weights = np.linalg.lstsq(small_system, target[: j + 2], rcond=None)[0]
            iterations += 1
            estimate = np.linalg.norm(target[: j + 2] - small_system @ weights)
            breakdown = next_norm <= np.finfo(float).eps * np.linalg.norm(small_system[:, j])
            if estimate <= rtol * rhs_norm or breakdown or j + 1 == restart:
                break
            basis[:, j + 1] = action / next_norm

        solution += active @ weights
        residual = rhs - matvec(solution)
        residual_norm = norm(residual)
        relative_residual = residual_norm / rhs_norm
        if relative_residual <= rtol:
            return GmresResult(solution, True, iterations, relative_residual)
        if breakdown or not np.isfinite(relative_residual):
            break
    return GmresResult(solution, False, iterations, relative_residual)
