"""Bound numerical parallelism without changing process-wide defaults at import."""
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Integral
import os

_budget = ContextVar('pdvci_workers', default=None)
_blas_budget = ContextVar('pdvci_blas_threads', default=None)
_coefficient_budget = ContextVar('pdvci_coefficient_bytes', default=512*1024**2)


def coefficient_memory_limit():
    return _coefficient_budget.get()


@contextmanager
def coefficient_memory_policy(maximum_bytes):
    """Explicit scoped limit for exact matrix-coefficient contractions."""
    if isinstance(maximum_bytes,bool) or not isinstance(maximum_bytes,Integral) or maximum_bytes<1:
        raise ValueError('Positive integer coefficient storage budget required')
    token=_coefficient_budget.set(int(maximum_bytes))
    try:yield
    finally:_coefficient_budget.reset(token)


def worker_count(workers=None, *, maximum=None):
    """Resolve an explicit request within the active/environment CPU budget.

    PDVCI_NUM_THREADS defaults to two. Zero/None requests automatic use of
    that budget. A surrounding execution_policy can reduce or enlarge it.
    """
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 0):
        raise ValueError('workers must be a nonnegative integer or None')
    limit = _budget.get()
    if limit is None:
        raw = os.environ.get('PDVCI_NUM_THREADS', '2')
        try:
            limit = int(raw)
        except ValueError as exc:
            raise ValueError('PDVCI_NUM_THREADS must be a positive integer') from exc
        if limit < 1:
            raise ValueError('PDVCI_NUM_THREADS must be a positive integer')
    count = min(workers or limit, limit, os.cpu_count() or 1)
    return max(1, min(count, maximum)) if maximum is not None else count


@contextmanager
def execution_policy(workers=2, *, blas_threads=1):
    """Scope PDVCI/Numba workers and BLAS threads; restore on exit or error.

    Use one controlling Python thread for this context: BLAS limits are
    process-wide. Independent numerical processes need separate budgets.
    """
    from numba import get_num_threads, set_num_threads, config
    from threadpoolctl import threadpool_limits
    for value in (workers, blas_threads):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError('positive integer thread budgets required')
    token = _budget.set(int(workers))
    blas_token = _blas_budget.set(int(blas_threads))
    previous = get_num_threads()
    try:
        set_num_threads(min(worker_count(), config.NUMBA_NUM_THREADS))
        with threadpool_limits(limits=int(blas_threads), user_api='blas'):
            yield
    finally:
        set_num_threads(previous)
        _budget.reset(token)
        _blas_budget.reset(blas_token)


@contextmanager
def numba_workers(workers=None):
    """Respect both the PDVCI budget and a caller's current Numba mask."""
    from numba import get_num_threads, set_num_threads
    previous = get_num_threads()
    count = min(previous, worker_count(workers))
    try:
        if count != previous:
            set_num_threads(count)
        yield count
    finally:
        if count != previous:
            set_num_threads(previous)


def timing_resource_key():
    """Declared CPU/BLAS controls without scanning loaded shared libraries.

    External thread-limit changes should use execution_policy or clear the
    solver timing history. Library discovery costs are not added to solves.
    """
    from numba import get_num_threads
    names=('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS',
           'BLIS_NUM_THREADS','OMP_NUM_THREADS')
    return worker_count(),get_num_threads(),_blas_budget.get(),tuple((n,os.environ.get(n)) for n in names)
