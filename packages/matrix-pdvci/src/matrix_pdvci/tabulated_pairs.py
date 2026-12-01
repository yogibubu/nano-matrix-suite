"""Selected VCI projection of saved modal one/pair operators.

Pair tensors may contain a native PES increment and mixed kinetic terms.
Higher-mode residuals belong to a separate explicitly retained operator.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _pair_matrix(one, pairs, supports, pair_index, rows, constant):
    size, modes = rows.shape
    result = np.zeros((size, size))
    for a in range(size):
        for b in range(a+1):
            first = -1; second = -1; differences = 0
            for i in range(modes):
                if rows[a, i] != rows[b, i]:
                    differences += 1
                    if differences == 1: first = i
                    elif differences == 2: second = i
                    else: break
            value = 0.
            if differences == 0:
                value = constant
                for i in range(modes):
                    value += one[i, rows[a, i], rows[b, i]]
                for k in range(len(supports)):
                    i, j = supports[k]
                    value += pairs[k, rows[a, i], rows[b, i], rows[a, j], rows[b, j]]
            elif differences == 1:
                i = first
                value = one[i, rows[a, i], rows[b, i]]
                for j in range(modes):
                    k = pair_index[i, j]
                    if k < 0: continue
                    if i < j:
                        value += pairs[k, rows[a, i], rows[b, i], rows[a, j], rows[b, j]]
                    else:
                        value += pairs[k, rows[a, j], rows[b, j], rows[a, i], rows[b, i]]
            elif differences == 2:
                i, j = first, second; k = pair_index[i, j]
                if k >= 0:
                    value = pairs[k, rows[a, i], rows[b, i], rows[a, j], rows[b, j]]
            result[a, b] = value; result[b, a] = value
    return result


def project_modal_pairs(one, pair_supports, pair_integrals, occupations, *, constant=0.,
                       maximum_workspace_bytes=128*1024**2):
    """Exact finite-space real projection; only disconnected rows are zero."""
    one = np.asarray(one); pairs = np.asarray(pair_integrals)
    supports = np.asarray(pair_supports); rows = np.asarray(occupations)
    if (one.ndim != 3 or one.shape[1] != one.shape[2] or not len(one)
            or np.iscomplexobj(one) or np.iscomplexobj(pairs)
            or supports.ndim != 2 or supports.shape[1] != 2 or supports.dtype.kind not in 'iu'
            or pairs.shape != (len(supports),)+(one.shape[1],)*4
            or not np.all(np.isfinite(one)) or not np.all(np.isfinite(pairs))
            or not np.allclose(one, one.swapaxes(1, 2), atol=1e-10, rtol=1e-12)
            or not np.allclose(pairs, pairs.transpose(0, 2, 1, 4, 3), atol=1e-9, rtol=1e-12)
            or np.any(supports < 0) or np.any(supports >= len(one))
            or np.any(supports[:, 0] >= supports[:, 1])
            or len(np.unique(supports, axis=0)) != len(supports)
            or rows.ndim != 2 or rows.shape[1] != len(one) or rows.dtype.kind not in 'iu'
            or not len(rows) or np.any(rows < 0) or np.any(rows >= one.shape[1])
            or len(np.unique(rows, axis=0)) != len(rows) or not np.isfinite(constant)):
        raise ValueError('real Hermitian modal tensors and unique bounded products required')
    if (not isinstance(maximum_workspace_bytes, int) or maximum_workspace_bytes < 8*len(rows)**2):
        raise MemoryError('selected pair matrix exceeds explicit workspace budget')
    lookup = np.full((len(one), len(one)), -1, dtype=np.int64)
    for k, (i, j) in enumerate(supports): lookup[i, j] = lookup[j, i] = k
    return _pair_matrix(one, pairs, supports, lookup, rows, float(constant))


@njit(cache=True, nogil=True)
def _weighted_product_values(weighted, occupations, indices):
    result = np.ones((len(indices), len(occupations)))
    for sample in range(len(indices)):
        for row in range(len(occupations)):
            value = 1.
            for mode in range(len(weighted)):
                q = indices[sample, mode]
                value *= weighted[mode][q, occupations[row, mode]]
            result[sample, row] = value
    return result


@njit(cache=True, nogil=True)
def _sampled_product_values(modals, occupations, indices, proposal):
    """Importance-weighted products, without dividing by a nodal ground wave."""
    weighted = np.empty(modals.shape)
    for mode in range(len(modals)):
        for q in range(modals.shape[1]):
            scale = 1./np.sqrt(proposal[mode, q])
            for level in range(modals.shape[2]):
                weighted[mode, q, level] = modals[mode, q, level]*scale
    return _weighted_product_values(weighted, occupations, indices)


def sampled_product_values(modals, occupations, indices, proposal, *, workers=1):
    """Validated importance-weighted modal products on saved product draws."""
    u, rows, ids, p = map(np.asarray, (modals, occupations, indices, proposal))
    if (u.ndim != 3 or np.iscomplexobj(u) or not np.all(np.isfinite(u))
            or rows.ndim != 2 or rows.shape[1] != len(u) or rows.dtype.kind not in 'iu'
            or ids.ndim != 2 or ids.shape[1] != len(u) or ids.dtype.kind not in 'iu'
            or np.any(rows < 0) or np.any(rows >= u.shape[2])
            or np.any(ids < 0) or np.any(ids >= u.shape[1])
            or p.shape != u.shape[:2] or np.iscomplexobj(p)
            or not np.all(np.isfinite(p)) or np.any(p <= 0)
            or not np.allclose(p.sum(axis=1), 1., atol=1e-12, rtol=0)):
        raise ValueError('finite real modal functions, bounded products and normalized positive proposal required')
    if not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError('sample projection requires between one and 32 workers')
    if workers == 1 or len(ids) < 2:
        return _sampled_product_values(u, rows, ids, p)
    from concurrent.futures import ThreadPoolExecutor
    # Each worker owns disjoint sample rows. Numba releases the GIL; BLAS is
    # called only after this pool closes, so these thread budgets do not add.
    edges = np.linspace(0, len(ids), min(workers, len(ids))+1, dtype=int)
    result = np.empty((len(ids), len(rows)))
    def block(pair):
        start, stop = pair
        return start, stop, _sampled_product_values(u, rows, ids[start:stop], p)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start, stop, values in pool.map(block, zip(edges[:-1], edges[1:])):
            result[start:stop] = values
    return result


def modal_mixture_indices(modals, occupations, uniforms):
    """Draw the uniform mixture of selected product densities, including nodes.

    Column zero chooses a product, the remaining columns sample its individual
    modal densities. This is a *joint* mixture, not a product of its marginals.
    The caller supplies uniform values so nested/scrambled sequences and their
    provenance remain under the quadrature owner's control.
    """
    u, rows, draws = map(np.asarray, (modals, occupations, uniforms))
    if (u.ndim != 3 or np.iscomplexobj(u) or not np.all(np.isfinite(u))
            or rows.ndim != 2 or not len(rows) or rows.shape[1] != len(u)
            or rows.dtype.kind not in 'iu' or np.any(rows < 0) or np.any(rows >= u.shape[2])
            or draws.ndim != 2 or draws.shape[1] != len(u)+1
            or np.iscomplexobj(draws) or not np.all(np.isfinite(draws))
            or np.any(draws < 0) or np.any(draws >= 1)
            or not np.allclose(np.sum(u*u, axis=1), 1., atol=1e-12, rtol=1e-12)):
        raise ValueError('normalized real modals, bounded products and uniforms in [0,1) required')
    selected = rows[np.minimum(len(rows)-1, (draws[:, 0]*len(rows)).astype(int))]
    ids = np.empty((len(draws), len(u)), dtype=np.int64)
    for mode in range(len(u)):
        cdf = np.cumsum(u[mode]**2, axis=0)
        cdf[-1] = 1.
        for level in np.unique(selected[:, mode]):
            mask = selected[:, mode] == level
            ids[mask, mode] = np.searchsorted(cdf[:, level], draws[mask, mode+1], side='right')
    return ids


def modal_mixture_product_values(modals, occupations, indices, proposal, *, workers=1):
    """Products divided by the exact square root of their joint mixture.

    ``proposal`` is a positive factorized reference used only for stable
    evaluation. Its factors cancel analytically. No empirical normalization or
    sampled Gram inverse is used: every row has squared norm exactly Nproducts.
    """
    b = sampled_product_values(modals, occupations, indices, proposal, workers=workers)
    density_ratio = np.einsum('ij,ij->i', b, b)/b.shape[1]
    if np.any(density_ratio <= 0) or not np.all(np.isfinite(density_ratio)):
        raise ValueError('sample lies outside the finite modal mixture support')
    b /= np.sqrt(density_ratio)[:, None]
    return b


def project_sampled_residual(modals, occupations, indices, proposal, values, *,
        constant_control=0., joint_modal_mixture=False, workers=1, sample_batch_size=None,
        maximum_workspace_bytes=128*1024**2):
    """Retain the full sampled residual, integrating its constant part exactly.

    The scalar control must be frozen before production quadrature. No data
    or matrix coefficients are discarded. Returning the sampled Gram diagonal
    exposes coverage errors independently of small eigensolver residuals.
    """
    rows, ids, v = map(np.asarray, (occupations, indices, values))
    if (v.ndim != 1 or len(v) != len(ids) or not len(v) or np.iscomplexobj(v)
            or not np.all(np.isfinite(v)) or not np.isscalar(constant_control) or np.iscomplexobj(constant_control)
            or not np.isfinite(constant_control)):
        raise ValueError('finite real residual values and frozen constant control required')
    if sample_batch_size is not None and (not isinstance(sample_batch_size, int) or sample_batch_size < 1):
        raise ValueError('positive sample batch size required')
    batch = len(v) if sample_batch_size is None else min(len(v), sample_batch_size)
    required = 24*batch*len(rows)+24*len(rows)**2
    if required > maximum_workspace_bytes:
        raise MemoryError('sampled residual projection exceeds explicit workspace budget')
    matrix = np.zeros((len(rows), len(rows))); gram = np.zeros(len(rows))
    for start in range(0, len(v), batch):
        stop = min(len(v), start+batch)
        if joint_modal_mixture:
            b = modal_mixture_product_values(modals, rows, ids[start:stop], proposal, workers=workers)
        else:
            b = sampled_product_values(modals, rows, ids[start:stop], proposal, workers=workers)
        matrix += b.T@((v[start:stop]-float(constant_control))[:, None]*b)
        gram += np.sum(b*b, axis=0)
    matrix /= len(v); gram /= len(v)
    matrix[np.diag_indices(len(rows))] += float(constant_control)
    return matrix, gram


@njit(cache=True)
def _triple_product_matrix(coordinate, cubic, rows):
    size, modes = rows.shape
    result = np.zeros((size, size))
    for a in range(size):
        for b in range(a+1):
            changed = np.empty(3, dtype=np.int64); count = 0
            for i in range(modes):
                if rows[a, i] != rows[b, i]:
                    if count < 3: changed[count] = i
                    count += 1
                    if count == 4: break
            value = 0.
            if count == 3:
                i, j, k = changed
                value = cubic[i, j, k]*coordinate[i, rows[a, i], rows[b, i]]*coordinate[j, rows[a, j], rows[b, j]]*coordinate[k, rows[a, k], rows[b, k]]
            elif count == 2:
                i, j = changed[:2]
                for k in range(modes):
                    if k == i or k == j: continue
                    value += cubic[i, j, k]*coordinate[i, rows[a, i], rows[b, i]]*coordinate[j, rows[a, j], rows[b, j]]*coordinate[k, rows[a, k], rows[b, k]]
            elif count == 1:
                i = changed[0]
                for j in range(modes):
                    if j == i: continue
                    for k in range(j+1, modes):
                        if k == i: continue
                        value += cubic[i, j, k]*coordinate[i, rows[a, i], rows[b, i]]*coordinate[j, rows[a, j], rows[b, j]]*coordinate[k, rows[a, k], rows[b, k]]
            elif count == 0:
                for i in range(modes):
                    for j in range(i+1, modes):
                        for k in range(j+1, modes):
                            value += cubic[i, j, k]*coordinate[i, rows[a, i], rows[b, i]]*coordinate[j, rows[a, j], rows[b, j]]*coordinate[k, rows[a, k], rows[b, k]]
            result[a, b] = value; result[b, a] = value
    return result


def project_modal_triple_products(coordinate, cubic, occupations, *, maximum_workspace_bytes=128*1024**2):
    """Project sum_{i<j<k} Cijk Xi Xj Xk without storing six-index tensors.

    C is a symmetric coefficient tensor, not a derivative tensor. Repeated
    supports belong to the existing one/pair owner and must be zero here.
    """
    x, c, rows = map(np.asarray, (coordinate, cubic, occupations))
    if (x.ndim != 3 or x.shape[1] != x.shape[2] or not len(x)
            or c.shape != (len(x),)*3 or any(np.iscomplexobj(v) or not np.all(np.isfinite(v)) for v in (x, c))
            or not np.allclose(x, x.swapaxes(1, 2), atol=1e-12, rtol=1e-12)
            or not np.allclose(c, c.swapaxes(0, 1), atol=1e-12, rtol=1e-12)
            or not np.allclose(c, c.swapaxes(1, 2), atol=1e-12, rtol=1e-12)
            or np.any(c[np.arange(len(x)), np.arange(len(x)), :])
            or rows.ndim != 2 or rows.shape[1] != len(x) or rows.dtype.kind not in 'iu'
            or not len(rows) or np.any(rows < 0) or np.any(rows >= x.shape[1])
            or len(np.unique(rows, axis=0)) != len(rows)):
        raise ValueError('real Hermitian factors, symmetric distinct-mode coefficients and bounded unique products required')
    if 8*len(rows)**2 > maximum_workspace_bytes:
        raise MemoryError('triple product projection exceeds explicit workspace budget')
    return _triple_product_matrix(x, c, rows)


@njit(cache=True)
def _pair_products(factors, coupling, rows):
    result = np.zeros((len(rows), len(rows)), dtype=np.complex128)
    for a in range(len(rows)):
        for b in range(a+1):
            first = -1; second = -1; differences = 0
            for i in range(rows.shape[1]):
                if rows[a, i] != rows[b, i]:
                    differences += 1
                    if differences == 1: first = i
                    elif differences == 2: second = i
                    else: break
            value = 0.j
            if differences == 2:
                i, j = first, second
                value = coupling[i, j]*factors[i, rows[a, i], rows[b, i]]*factors[j, rows[a, j], rows[b, j]]
            elif differences == 1:
                i = first
                for j in range(rows.shape[1]):
                    if j != i:
                        value += coupling[i, j]*factors[i, rows[a, i], rows[b, i]]*factors[j, rows[a, j], rows[b, j]]
            elif differences == 0:
                for i in range(rows.shape[1]):
                    for j in range(i+1, rows.shape[1]):
                        value += coupling[i, j]*factors[i, rows[a, i], rows[b, i]]*factors[j, rows[a, j], rows[b, j]]
            result[a, b] = value; result[b, a] = np.conj(value)
    return result


def project_modal_pair_products(factors, coupling, occupations, *, maximum_workspace_bytes=128*1024**2):
    """Exact selected projection of sum_{i<j} Cij Ai Aj, including momenta.

    Blocks with different retained sizes can pad their factors with exact
    zeros, after validating their own configuration bounds. No four-index
    pair tensors are allocated.
    """
    f, c, rows = map(np.asarray, (factors, coupling, occupations))
    if (f.ndim != 3 or f.shape[1] != f.shape[2] or not len(f) or not np.all(np.isfinite(f))
            or not np.allclose(f, f.conj().swapaxes(1, 2), atol=1e-10, rtol=1e-12)
            or c.shape != (len(f), len(f)) or np.iscomplexobj(c) or not np.all(np.isfinite(c))
            or not np.allclose(c, c.T, atol=1e-12, rtol=1e-12) or np.any(np.diag(c))
            or rows.ndim != 2 or rows.shape[1] != len(f) or rows.dtype.kind not in 'iu'
            or not len(rows) or np.any(rows < 0) or np.any(rows >= f.shape[1])
            or len(np.unique(rows, axis=0)) != len(rows)):
        raise ValueError('Hermitian factors, real symmetric off-diagonal coefficients and unique bounded products required')
    if 32*len(rows)**2 > maximum_workspace_bytes:
        raise MemoryError('pair product matrix exceeds explicit workspace budget')
    return np.real_if_close(_pair_products(f.astype(complex), c.astype(float), rows))
