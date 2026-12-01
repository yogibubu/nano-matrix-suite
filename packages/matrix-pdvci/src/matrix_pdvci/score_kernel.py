"""Native, deterministic parallel scoring in the requested-root space."""
import os
import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads, config


@njit(cache=True)
def _candidate(a, x, xc, yc, c, den, ptr, indices, values, strength, u, v, ox, xo, z, w, diagonal, moments, extra):
    nr = xc.shape[1]
    score = 0.0
    delta = np.zeros((len(moments), nr, nr), dtype=np.complex128)
    # All Q--Q paths through a, projected onto roots before contraction.
    for edge in range(ptr[a], ptr[a+1]):
        b = indices[edge]
        d = np.zeros(nr, dtype=np.complex128)
        for j in range(x.shape[1]):
            factor = values[edge] * x[a,j] / den[b,j]
            for r in range(nr):
                d[r] += factor*c[j,r]
        for k in range(len(moments)):
            for r in range(nr):
                for t in range(nr):
                    delta[k,r,t] += u[k,b,r]*d[t] + d[r].conjugate()*v[k,b,t]
    for r in range(nr):
        for t in range(nr):
            reduced = 0.0
            for k in range(len(moments)):
                value = (extra[k,a,r,t] + delta[k,r,t] + u[k,a,r]*(xc[a,t]+yc[a,t])
                    + (xc[a,r]+yc[a,r]).conjugate()*v[k,a,t]
                    + xc[a,r].conjugate()*ox[k,a,t]+xo[k,a,r]*xc[a,t]
                    - diagonal[k,a]*xc[a,r].conjugate()*xc[a,t]
                    - .5*(xc[a,r].conjugate()*w[k,a,t]+z[k,a,r]*xc[a,t]))
                reduced += abs(moments[k,r,t]-value)**2
            score = max(score, abs(strength[r,t]-reduced))
    return score


@njit(cache=True)
def _serial(x, xc, yc, c, den, ptr, indices, values, strength, u, v, ox, xo, z, w, diagonal, moments, extra, active):
    result = np.zeros(len(x))
    for position in range(len(active)):
        a = active[position]
        result[a] = _candidate(a, x, xc, yc, c, den, ptr, indices, values, strength, u, v, ox, xo, z, w, diagonal, moments, extra)
    return result

@njit(cache=True, parallel=True)
def _parallel(x, xc, yc, c, den, ptr, indices, values, strength, u, v, ox, xo, z, w, diagonal, moments, extra, active):
    result = np.zeros(len(x))
    for position in prange(len(active)):
        a = active[position]
        result[a] = _candidate(a, x, xc, yc, c, den, ptr, indices, values, strength, u, v, ox, xo, z, w, diagonal, moments, extra)
    return result



def score_candidates(*arrays, workers=0, extra=None):
    """Each candidate owns its result; no cross-thread floating-point reduction.

    Automatic mode caps at four threads and uses serial code for small Q.
    Compilation on first use is not included in warmed benchmark timings.
    """
    if workers < 0:
        raise ValueError('workers must be nonnegative')
    if extra is None:
        nr = arrays[1].shape[1]
        extra = np.zeros((len(arrays[-1]),len(arrays[0]),nr,nr),dtype=complex)
    active = np.flatnonzero(np.any(arrays[0] != 0, axis=1) | np.any(arrays[2] != 0, axis=1) | np.any(extra != 0,axis=(0,2,3)))
    requested = workers or min(4, os.cpu_count() or 1)
    count = min(requested, config.NUMBA_NUM_THREADS)
    if count == 1 or (workers == 0 and len(arrays[0]) < 128):
        return _serial(*arrays, extra, active)
    previous = get_num_threads()
    try:
        set_num_threads(count)
        return _parallel(*arrays, extra, active)
    finally:
        set_num_threads(previous)
