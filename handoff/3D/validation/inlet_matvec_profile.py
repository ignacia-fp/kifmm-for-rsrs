"""Timing wrappers for the inlet benchmark, without modifying operator actions."""

from collections import defaultdict
from contextlib import contextmanager
import ctypes
from time import perf_counter
from types import SimpleNamespace

from scipy.sparse.linalg import LinearOperator


class MatvecProfile:
    def __init__(self):
        self.times = defaultdict(float)
        self.operator = "outer"
        self.native_calls = []
        self.legacy_l2l = False

    @contextmanager
    def stage(self, operator):
        previous, self.operator = self.operator, operator
        try:
            yield
        finally:
            self.operator = previous

    def wrap(self, category, function):
        def timed(*args, **kwargs):
            start = perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                self.times[f"{category}.{self.operator}"] += perf_counter() - start
        return timed

    def call(self, operator, function, values):
        with self.stage(operator):
            return function(values)

    def communicator(self, comm):
        return TimedComm(comm, self)

    def instrument_distributed(self, session):
        action = session._apply
        if session.__class__.__name__ == "DistributedHelmholtzSession":
            from bempp_cl.api.fmm.kifmm import _load_kifmm_library
            native = getattr(_load_kifmm_library(), "kifmm_helmholtz_mpi_apply_l2l_compare", None)
            if native is not None:
                native.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                   ctypes.POINTER(ctypes.c_double), ctypes.c_int]
                native.restype = ctypes.c_int
                action = self.native_action(native, action)
        session._apply = self.wrap("kifmm", action)
        for name in ("_near", "near", "_singular"):
            action = getattr(session, name, None)
            if action is None:
                continue
            if name == "_singular":
                setattr(session, name, self.correction_operator(action))
            else:
                setattr(session, name, self.wrap("corrections", action))

    def native_action(self, native, fallback):
        names = ("charge_exchange", "near_exchange", "upward", "multipole_exchange",
                 "gather", "root_tree", "scatter", "downward", "leaf_targets",
                 "l2l", "m2l", "l2l_parents", "l2l_child_updates", "m2l_targets",
                 "m2l_target_parents", "m2l_real_slots_pool0", "m2l_real_slots_pool1",
                 "m2l_processed_slots", "l2l_setup", "l2l_pack", "l2l_multiply",
                 "l2l_writeback", "l2l_blocks", "l2l_block_width",
                 "l2l_parent_coeffs", "l2l_child_coeffs", "l2l_levels")

        def apply(*args):
            if self.operator != "Hk":
                return fallback(*args)
            values = (ctypes.c_double * len(names))()
            start = perf_counter()
            status = native(*args, values, int(self.legacy_l2l))
            self.native_calls.append(dict(zip(names, values)) | {"total": perf_counter() - start})
            return status

        return apply

    def instrument_serial(self, session):
        session._clear = self.wrap("kifmm", session._clear)
        session._attach_charges = self.wrap("kifmm", session._attach_charges)
        session._evaluate_fmm = self.wrap("kifmm", session._evaluate_fmm)
        session._copy_result = self.wrap("kifmm", session._copy_result)
        if session._singular_correction is not None:
            session._singular_correction = self.correction_operator(session._singular_correction)

    def correction_operator(self, action):
        def apply(values):
            mpi_key = f"bempp_mpi.{self.operator}"
            before = self.times[mpi_key]
            start = perf_counter()
            result = action @ values
            self.times[f"corrections.{self.operator}"] += (
                perf_counter() - start - (self.times[mpi_key] - before)
            )
            return result
        return LinearOperator(action.shape, matvec=apply, dtype=action.dtype)

    def descriptor(self, descriptor):
        if descriptor.singular_part is None:
            return descriptor
        action = self.correction_operator(descriptor.singular_part.weak_form().to_sparse())
        weak = SimpleNamespace(to_sparse=lambda: action)
        return descriptor._replace(singular_part=SimpleNamespace(weak_form=lambda: weak))


class TimedComm:
    def __init__(self, comm, profile):
        self.comm = comm
        self.profile = profile

    def __getattr__(self, name):
        method = getattr(self.comm, name)
        if name in {"allgather", "allreduce", "Allreduce"} and self.comm.size > 1:
            return self.profile.wrap("bempp_mpi", method)
        return method
