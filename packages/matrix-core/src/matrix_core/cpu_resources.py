"""Explicit CPU budgets for nested native electronic-response libraries.

This module uses only the standard library until activate() is entered, so
launchers can set vendor controls before NumPy and PySCF are imported.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import ctypes
import os
import platform
import subprocess


def physical_cpu_budget():
    if platform.system() == 'Darwin':
        value = subprocess.check_output(['sysctl', '-n', 'hw.physicalcpu'], text=True, timeout=5)
        return int(value)
    allowed = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else range(os.cpu_count() or 1)
    from pathlib import Path
    pairs = set()
    for cpu in allowed:
        root = Path('/sys/devices/system/cpu') / f'cpu{cpu}' / 'topology'
        try:
            pairs.add(((root/'physical_package_id').read_text().strip(), (root/'core_id').read_text().strip()))
        except OSError:
            return len(allowed)
    return len(pairs) or 1


@dataclass(frozen=True)
class CPUThreadBudget:
    openmp: int
    blas: int = 1
    concurrent_jobs: int = 1
    cpu_limit: int | None = None

    def __post_init__(self):
        for name in ('openmp', 'blas', 'concurrent_jobs'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('CPU thread and job counts must be positive integers')
        limit = physical_cpu_budget() if self.cpu_limit is None else self.cpu_limit
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError('CPU limit must be a positive integer')
        if self.openmp*self.blas*self.concurrent_jobs > limit:
            raise ValueError('Nested thread budgets exceed the declared physical CPU allocation')
        object.__setattr__(self, 'cpu_limit', limit)

    def environment(self):
        return dict(OMP_NUM_THREADS=str(self.openmp), OPENBLAS_NUM_THREADS=str(self.blas),
                    MKL_NUM_THREADS=str(self.blas), VECLIB_MAXIMUM_THREADS=str(self.blas),
                    BLIS_NUM_THREADS=str(self.blas), OMP_MAX_ACTIVE_LEVELS='1')

    @contextmanager
    def activate(self):
        """Limit loaded runtimes and restore all scopes, including after errors.

        Accelerate's explicit API is thread-local. Vendor environment controls
        must also be set by the launcher before importing numerical libraries.
        """
        from threadpoolctl import threadpool_limits, threadpool_info
        with ExitStack() as stack:
            stack.enter_context(threadpool_limits(limits=self.openmp, user_api='openmp'))
            stack.enter_context(threadpool_limits(limits=self.blas, user_api='blas'))
            report = dict(openmp=self.openmp, blas=self.blas, concurrent_jobs=self.concurrent_jobs,
                          cpu_limit=self.cpu_limit, threadpools=threadpool_info(),
                          accelerate_calling_thread_single=False)
            if platform.system() == 'Darwin' and self.blas == 1:
                try:
                    library = ctypes.CDLL('/System/Library/Frameworks/Accelerate.framework/Accelerate')
                    get, set_ = library.BLASGetThreading, library.BLASSetThreading
                except (OSError, AttributeError):
                    report['accelerate_api'] = 'unavailable; launch-time vendor controls apply'
                else:
                    get.argtypes=[];get.restype=ctypes.c_uint
                    set_.argtypes=[ctypes.c_uint];set_.restype=ctypes.c_int
                    previous=get()
                    if set_(1) != 0:
                        raise RuntimeError('Accelerate rejected the single-thread BLAS policy')
                    stack.callback(set_, previous)
                    report['accelerate_calling_thread_single'] = True
            yield report
