"""Exact low-degree polynomial projection in ragged coupled product blocks."""
from itertools import combinations
import numpy as np
from numba import njit, prange, get_num_threads, set_num_threads


@njit(cache=True, nogil=True)
def _selected_projection(rows, coefficients, blocks, moments, starts, dimensions, offsets, terms,
                         bucket_keys=None, mirror_lower=True):
    size, count = rows.shape
    result = np.zeros((size, size), dtype=coefficients.dtype)
    radix = count+1
    maximum_factors = blocks.shape[1]
    for a in prange(size):
        for b in range(a+1 if mirror_lower else size):
            key = 0; changed = 0
            for block in range(count):
                if rows[a, block] != rows[b, block]:
                    changed += 1
                    if changed > maximum_factors: break
                    key = key*radix+block+1
            if changed > maximum_factors: continue
            bucket = key
            if bucket_keys is not None:
                bucket = np.searchsorted(bucket_keys, key)
                if bucket == len(bucket_keys) or bucket_keys[bucket] != key:
                    continue
            value = 0.
            for position in range(offsets[bucket], offsets[bucket+1]):
                term = terms[position]; product = coefficients[term]
                for factor in range(maximum_factors):
                    block = blocks[term, factor]
                    if block < 0: break
                    product *= moments[starts[term, factor]+rows[a, block]*dimensions[block]+rows[b, block]]
                value += product
            result[a, b] = value
            if mirror_lower and a != b:
                result[b, a] = np.conj(value)
    return result


_selected_projection_parallel = njit(cache=True, nogil=True, parallel=True)(_selected_projection.py_func)


def project_saved_product_integrals(occupations, coefficients, factors, dimensions, *,
                                    workers=1, maximum_workspace_bytes=128*1024**2):
    """Existing support-bucket projection generalized to saved modal factors.

    The monomial API below retains its original three-degree contract. This
    interface reuses the same kernel for general kinetic/property integrals.
    Compact sorted buckets avoid a mode_count**maximum_support allocation.
    No matrix entry or local integral is thresholded. Both triangles are
    evaluated independently so the caller can detect non-Hermitian input.
    """
    rows = np.asarray(occupations)
    dimensions = np.asarray(dimensions, dtype=np.int64)
    factors = tuple(tuple(sorted(term, key=lambda x: x[0])) for term in factors)
    if (rows.ndim != 2 or rows.dtype.kind not in 'iu' or not len(rows)
            or dimensions.shape != (rows.shape[1],) or np.any(dimensions < 1)
            or np.any(rows < 0) or np.any(rows >= dimensions[None, :])
            or len(np.unique(rows, axis=0)) != len(rows) or len(coefficients) != len(factors)
            or not isinstance(workers, int) or workers < 1):
        raise ValueError('Unique bounded modal products, compatible factors and positive workers required')
    dtype = np.result_type(np.asarray(coefficients), *[m.dtype for term in factors for _, m in term], np.float64)
    coefficients = np.asarray(coefficients, dtype=dtype)
    if not np.all(np.isfinite(coefficients)):
        raise ValueError('Finite product coefficients required')
    width = max((len(term) for term in factors), default=0)
    blocks = np.full((len(factors), width), -1, dtype=np.int64)
    starts = np.zeros_like(blocks)
    bank, arrays, offset, buckets = {}, [], 0, {}
    radix = len(dimensions)+1
    for term, local in enumerate(factors):
        support = [i for i, _ in local]
        if len(set(support)) != len(support):
            raise ValueError('A local factor may occur only once per product')
        for position, (axis, matrix) in enumerate(local):
            matrix = np.asarray(matrix, dtype=dtype)
            if (not 0 <= axis < len(dimensions) or matrix.shape != (dimensions[axis],)*2
                    or not np.all(np.isfinite(matrix))):
                raise ValueError('Local product integral differs from its modal dimension')
            key = axis, matrix.tobytes()
            if key not in bank:
                bank[key] = offset
                arrays.append(matrix.ravel())
                offset += matrix.size
            blocks[term, position] = axis
            starts[term, position] = bank[key]
        for count in range(len(support)+1):
            for subset in combinations(support, count):
                key = 0
                for axis in subset:
                    key = key*radix+axis+1
                if key > np.iinfo(np.int64).max:
                    raise ValueError('Support key exceeds the existing integer kernel range')
                buckets.setdefault(key, []).append(term)
    keys = np.array(sorted(buckets), dtype=np.int64)
    offsets = np.r_[0, np.cumsum([len(buckets[key]) for key in keys])].astype(np.int64)
    terms = np.array([term for key in keys for term in buckets[key]], dtype=np.int64)
    required = (3*len(rows)**2*np.dtype(dtype).itemsize+offset*np.dtype(dtype).itemsize
                +blocks.nbytes+starts.nbytes+keys.nbytes+offsets.nbytes+terms.nbytes)
    if required > maximum_workspace_bytes:
        raise MemoryError('Saved product projection exceeds the explicit workspace budget')
    moments = np.concatenate(arrays) if arrays else np.empty(0, dtype=dtype)
    args = (rows.astype(np.int64), coefficients, blocks, moments, starts,
            dimensions, offsets, terms, keys, False)
    previous = get_num_threads()
    try:
        if workers > previous:
            from numba import config
            workers = min(workers, config.NUMBA_NUM_THREADS)
        set_num_threads(workers)
        function = _selected_projection if workers == 1 else _selected_projection_parallel
        return function(*args)
    finally:
        set_num_threads(previous)


def project_block_monomials(weighted_functions, coordinates, occupations, powers, coefficients, *,
                            maximum_workspace_bytes=128*1024**2):
    """Project a real polynomial of total degree <=3, retaining spectator deltas.

    Coordinates are concatenated in block order. Within a coupled block each
    monomial is integrated directly on that block's quadrature, never by
    multiplying truncated coordinate matrices. Only small local moment
    matrices are stored; no four- or six-index integrals are constructed.
    This projects a control function, not the separately sampled PES residual.
    """
    tables = tuple(np.asarray(u) for u in weighted_functions)
    axes = tuple(np.asarray(q) for q in coordinates)
    rows, powers, coefficients = map(np.asarray, (occupations, powers, coefficients))
    if (not tables or len(tables) != len(axes) or any(
            u.ndim != 2 or q.ndim != 2 or len(q) != len(u) or not min(u.shape) or not q.shape[1]
            or np.iscomplexobj(u) or np.iscomplexobj(q)
            or not np.all(np.isfinite(u)) or not np.all(np.isfinite(q))
            or not np.allclose(u.T@u, np.eye(u.shape[1]), atol=2e-10, rtol=2e-10)
            for u, q in zip(tables, axes))):
        raise ValueError('orthonormal real block functions and finite coordinate tables required')
    dimension = sum(q.shape[1] for q in axes)
    if (powers.ndim != 2 or powers.shape[1] != dimension or powers.dtype.kind not in 'iu'
            or np.any(powers < 0) or np.any(powers.sum(axis=1) > 3)
            or coefficients.shape != (len(powers),) or np.iscomplexobj(coefficients)
            or not np.all(np.isfinite(coefficients)) or rows.ndim != 2 or rows.shape[1] != len(tables)
            or rows.dtype.kind not in 'iu' or not len(rows) or np.any(rows < 0)
            or any(np.any(rows[:, i] >= u.shape[1]) for i, u in enumerate(tables))
            or len(np.unique(rows, axis=0)) != len(rows)):
        raise ValueError('bounded unique products and finite real monomials of degree <=3 required')
    slices = np.cumsum([0]+[q.shape[1] for q in axes])
    local_keys = [set() for _ in tables]; term_keys = []
    for power in powers:
        factors = []
        for i in range(len(tables)):
            key = tuple(map(int, power[slices[i]:slices[i+1]]))
            if any(key): local_keys[i].add(key); factors.append((i, key))
        term_keys.append(factors)
    cache_size = sum(len(keys)*u.shape[1]**2 for keys, u in zip(local_keys, tables))
    radix = len(tables)+1
    required = (8*cache_size+24*len(rows)**2+3*sum(u.nbytes for u in tables)
                +32*len(powers)*16+16*radix**3)
    if required > maximum_workspace_bytes:
        raise MemoryError('block polynomial projection exceeds workspace budget')
    moments = np.empty(cache_size); lookup = {}; offset = 0
    for i, (keys, u, q) in enumerate(zip(local_keys, tables, axes)):
        for key in sorted(keys):
            value = np.ones(len(q))
            for j, exponent in enumerate(key):
                if exponent: value *= q[:, j]**exponent
            moment = u.T@(value[:, None]*u)
            lookup[i, key] = offset; moments[offset:offset+moment.size] = moment.ravel()
            offset += moment.size
    blocks = np.full((len(powers), 3), -1, dtype=np.int64)
    starts = np.zeros_like(blocks); buckets = {}
    for term, factors in enumerate(term_keys):
        for k, (block, key) in enumerate(factors):
            blocks[term, k] = block; starts[term, k] = lookup[block, key]
        support = [block for block, _ in factors]
        for size in range(len(support)+1):
            for subset in combinations(support, size):
                key = 0
                for block in subset: key = key*radix+block+1
                buckets.setdefault(key, []).append(term)
    offsets = np.zeros(radix**3+1, dtype=np.int64); flat = []
    for key in range(radix**3):
        flat.extend(buckets.get(key, ())); offsets[key+1] = len(flat)
    return _selected_projection(rows, coefficients.astype(float), blocks, moments, starts,
                                np.array([u.shape[1] for u in tables]), offsets, np.array(flat, dtype=np.int64))
