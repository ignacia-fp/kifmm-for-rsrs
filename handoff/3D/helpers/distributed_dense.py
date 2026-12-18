"""Row-distributed dense Galerkin operators on a shared primal mesh."""

import numpy as np


def owned_slice(n, size, rank):
    return slice(n * rank // size, n * (rank + 1) // size)


def restricted_test_space(space, rows):
    """Restrict test functions, retaining their complete element supports."""
    from bempp_cl.api.space.space import SpaceBuilder

    if space.requires_dof_transformation or space.is_barycentric:
        raise NotImplementedError("Only untransformed primal spaces are supported")
    if not 0 <= rows.start < rows.stop <= space.global_dof_count:
        raise ValueError("Invalid or empty owned row interval")
    dofs = space.local2global
    active = ((dofs >= rows.start) & (dofs < rows.stop)
              & (space.local_multipliers != 0) & space.support[:, None])
    support = active.any(axis=1)
    local = np.zeros_like(dofs)
    # Zero-weight entries must still have valid indices. Map them to an
    # owned dof on the same element, so coloring remains race-free.
    for element in np.flatnonzero(support):
        mask = active[element]
        local[element] = int(dofs[element, mask][0]) - rows.start
        local[element, mask] = dofs[element, mask] - rows.start
    multipliers = np.where(active, space.local_multipliers, 0.0)
    builder = (SpaceBuilder(space.grid)
               .set_support(support)
               .set_normal_multipliers(space.normal_multipliers)
               .set_codomain_dimension(space.codomain_dimension)
               .set_order(space.order)
               .set_shapeset(space.shapeset.identifier)
               .set_identifier(space.identifier + "_owned_rows")
               .set_is_localised(False)
               .set_local2global(local)
               .set_local_multipliers(multipliers)
               .set_numba_evaluator(space.numba_evaluate))
    if space.has_surface_gradient:
        builder.set_numba_surface_gradient(space.numba_surface_gradient)
    if space.has_surface_curl:
        builder.set_numba_surface_curl(space.numba_surface_curl)
    result = builder.build()
    if result.global_dof_count != rows.stop - rows.start:
        raise RuntimeError("Restricted test space omitted owned rows")
    return result


def assemble_rows(operator, rows, parameters):
    """Assemble only owned rows using Bempp's regular and singular kernels."""
    from bempp_cl.core.dense_assembler import assemble_dense

    test = restricted_test_space(operator.dual_to_range, rows)
    if operator.domain.requires_dof_transformation or operator.domain.is_barycentric:
        raise NotImplementedError("Only untransformed primal trial spaces are supported")
    from copy import deepcopy

    parameters = deepcopy(parameters)
    minimum = operator.domain.order + operator.dual_to_range.order
    parameters.quadrature.regular = max(parameters.quadrature.regular, minimum)
    parameters.quadrature.singular = max(parameters.quadrature.singular, minimum)
    result = assemble_dense(operator.domain, test, parameters, operator.descriptor, "numba")
    expected = (rows.stop - rows.start, operator.domain.global_dof_count)
    if result.shape != expected:
        raise RuntimeError(f"Local matrix shape {result.shape}, expected {expected}")
    return result


def gather_vector(comm, local, n):
    """Replicate a coefficient vector, not a matrix, on all ranks."""
    from mpi4py import MPI

    local = np.ascontiguousarray(local, dtype=np.complex128)
    cuts = np.array([n * r // comm.size for r in range(comm.size + 1)])
    result = np.empty(n, dtype=np.complex128)
    if local.size != cuts[comm.rank + 1] - cuts[comm.rank]:
        raise ValueError("Local vector size disagrees with row partition")
    comm.Allgatherv(local, [result, np.diff(cuts), cuts[:-1], MPI.DOUBLE_COMPLEX])
    return result
