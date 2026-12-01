"""
Process pool for running rolling intrinsic simulations in parallel.

The rolling intrinsic spends its time in PuLP model building (Python) and CBC solves,
so threads do not help (GIL); separate processes do. Workers use the "spawn" start
method: the testing rolling intrinsic modules open a PostgreSQL connection at import,
and a forked child would share the parent's connection socket, which libpq does not
support. Spawned workers import the modules afresh and get their own connections.

Worker count: BESS_RI_WORKERS if set, else the CPUs this process may use (the Slurm
allocation inside a job). With 1 worker (or BESS_RI_WORKERS=1) everything runs in the
calling process, exactly as the serial code did.
"""

import atexit
import multiprocessing
import os
from concurrent.futures import Executor, Future, ProcessPoolExecutor

_executor = None


def ri_workers() -> int:
    """Number of worker processes for rolling intrinsic simulations."""
    if os.getenv("BESS_RI_WORKERS"):
        return max(1, int(os.environ["BESS_RI_WORKERS"]))
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        return os.cpu_count() or 1


class SerialExecutor(Executor):
    """Runs each task immediately in the calling process."""

    def submit(self, fn, /, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as e:
            future.set_exception(e)
        return future


def get_ri_executor() -> Executor:
    """Shared executor, created on first use and kept for the life of the process.

    It is module-level rather than an attribute of the PPO model so that it is never
    pickled when the model is saved.
    """
    global _executor
    if _executor is None:
        workers = ri_workers()
        if workers <= 1:
            _executor = SerialExecutor()
        else:
            _executor = ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
        atexit.register(_executor.shutdown)
    return _executor
