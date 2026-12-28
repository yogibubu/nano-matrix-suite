"""Exact PT2 moment update when only even-parity resonance pairs are added.

First-order cubic wave operators are unchanged. With delta A2 the removed
external second-order operator and delta N the newly internal A1†A1 entries,
the only change is D1 delta A2 + delta A2† D1
- (delta N D1 + D1 delta N)/2. No old moment is re-evaluated or rescaled.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from matrix_trinity.native_resonant_property import _field_value, _internal


@njit(nogil=True)
def _coefficients(pairs, states, data, memo):
    output = np.zeros((len(pairs), 4), np.complex128)
    for row in range(len(pairs)):
        i, j = pairs[row]; a = states[i]; b = states[j]; shift = b-a
        if np.sum(shift) % 2 or not np.any(shift) or _internal(a, shift, data):
            raise ValueError('Only newly internal even-parity pairs are admissible')
        counter = np.zeros(1, np.int64)
        output[row, 0] = -_field_value(10, a, shift, data, counter, 1000000000, memo)
        output[row, 1] = -_field_value(10, b, -shift, data, counter, 1000000000, memo)
        output[row, 2] = _field_value(13, a, shift, data, counter, 1000000000, memo)
        output[row, 3] = _field_value(13, b, -shift, data, counter, 1000000000, memo)
    return output


def harmonic_dipoles(states, first):
    """Finite-catalog D1; every lowered occupation must be in the catalog."""
    states = np.asarray(states); first = np.asarray(first)
    keys = [tuple(np.repeat(np.flatnonzero(s), s[s != 0])) for s in states]
    lookup = {key: i for i, key in enumerate(keys)}
    rows = []; columns = []; modes = []; weights = []
    for j, (state, key) in enumerate(zip(states, keys)):
        for mode in np.flatnonzero(state):
            lower = list(key); lower.remove(mode); i = lookup.get(tuple(lower))
            if i is None:
                raise ValueError('Dipole update requires a lowering-closed catalog')
            rows.extend((i, j)); columns.extend((j, i)); modes.extend((mode, mode))
            weights.extend((np.sqrt(state[mode]/2),)*2)
    modes = np.asarray(modes, int); weights = np.asarray(weights)
    return tuple(coo_matrix((d[modes]*weights, (rows, columns)),
                           shape=(len(states),)*2).tocsr() for d in first)


def even_projector_update(provider, states, pairs, first, *, workers=1, batch_size=256):
    """Sparse exact corrections, plus scalar coefficients for audit/restart."""
    states = np.asarray(states, np.int64); pairs = np.asarray(pairs, np.int64)
    if pairs.ndim != 2 or pairs.shape[1] != 2 or len(np.unique(np.sort(pairs, axis=1), axis=0)) != len(pairs):
        raise ValueError('Distinct endpoint pairs required')
    def evaluate(first_row):
        return _coefficients(pairs[first_row:first_row+batch_size], states,
                             provider.data, provider._field_cache())
    # Compile with this immutable data/memo signature before starting threads.
    _coefficients(pairs[:0], states, provider.data, provider._field_cache())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(evaluate, range(0, len(pairs), batch_size)))
    values = np.concatenate(parts) if parts else np.empty((0,4), complex)
    return even_projector_corrections(states, pairs, values, first), values


def even_projector_corrections(states, pairs, values, first):
    """Rebuild exact sparse corrections from saved scalar coefficients.

    This permits changing a declared resonance selection without repeating
    wave-operator evaluations. Coefficients must belong to these endpoint pairs
    and the unchanged first-order wave operator.
    """
    states = np.asarray(states, np.int64); pairs = np.asarray(pairs, np.int64)
    values = np.asarray(values, complex)
    if (pairs.ndim != 2 or pairs.shape[1] != 2
            or values.shape != (len(pairs), 4)
            or not np.all(np.isfinite(values))
            or np.any(pairs < 0) or np.any(pairs >= len(states))
            or np.any(pairs[:,0] == pairs[:,1])
            or len(np.unique(np.sort(pairs, axis=1), axis=0)) != len(pairs)):
        raise ValueError('Distinct matching endpoint pairs and finite coefficients required')
    np.testing.assert_allclose(values[:,2], values[:,3].conjugate(), atol=1e-10, rtol=1e-10)
    rows = np.r_[pairs[:,1], pairs[:,0]]; columns = np.r_[pairs[:,0], pairs[:,1]]
    shape = (len(states),)*2
    a2 = coo_matrix((np.r_[values[:,0], values[:,1]], (rows, columns)), shape=shape).tocsr()
    norm = coo_matrix((np.r_[values[:,2], values[:,3]], (rows, columns)), shape=shape).tocsr()
    corrections = []
    for dipole in harmonic_dipoles(states, first):
        one = dipole@a2-.5*dipole@norm
        delta = (one+one.getH()).tocsr(); delta.eliminate_zeros()
        corrections.append(delta)
    return tuple(corrections)


@njit(nogil=True)
def _numerators(pairs, states, data, memo):
    """Directed even numerators before division, including exact poles."""
    output = np.zeros((len(pairs), 2), np.complex128)
    for row in range(len(pairs)):
        i,j = pairs[row]
        if np.sum(states[j]-states[i])%2 or i==j:
            raise ValueError('Distinct even endpoint pairs required')
        for direction in range(2):
            a,b = (i,j) if direction==0 else (j,i)
            n = states[a]; shift = states[b]-n; counter = np.zeros(1,np.int64)
            output[row,direction] = (_field_value(1,n,shift,data,counter,1000000000,memo)
                +_field_value(8,n,shift,data,counter,1000000000,memo)
                -_field_value(9,n,shift,data,counter,1000000000,memo))
    return output


def even_resonance_numerators(provider, states, pairs, *, workers=1, batch_size=256, executor=None):
    """Screen new even resonances without first dividing by a small gap.

    A caller-owned executor retains bounded per-thread field caches across
    packets. The caller owns its lifetime; result order remains pair order.
    """
    states=np.asarray(states,np.int64);pairs=np.asarray(pairs,np.int64)
    if (pairs.ndim!=2 or pairs.shape[1]!=2 or np.any(pairs<0)
            or np.any(pairs>=len(states))):
        raise ValueError('Valid endpoint pairs required')
    _numerators(pairs[:0],states,provider.data,provider._field_cache())
    def evaluate(first):
        return _numerators(pairs[first:first+batch_size],states,provider.data,provider._field_cache())
    if batch_size < 1 or workers < 1:
        raise ValueError("Positive batch size and worker count required")
    if executor is None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts=list(pool.map(evaluate,range(0,len(pairs),batch_size)))
    else:
        parts=list(executor.map(evaluate,range(0,len(pairs),batch_size)))
    return np.concatenate(parts) if parts else np.empty((0,2),complex)
