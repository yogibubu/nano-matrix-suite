"""Selected products of orthonormal blocks with different quadrature grids.

A block may be multidimensional and internally coupled. Its weighted values
must already use the common physical integration measure. No PES or mode
separability assumption enters projection of a supplied full residual.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit
from scipy.linalg.blas import dsyrk
from scipy.sparse.linalg import LinearOperator,aslinearoperator
from .tabulated_pairs import _weighted_product_values


def _product_plan(rows):
    """Balanced product DAG: share repeated subproducts without nodal ratios."""
    leaves = []; pairs = []; next_slot = 0
    def branch(start, stop):
        nonlocal next_slot
        if stop-start == 1:
            levels, inverse = np.unique(rows[:, start], return_inverse=True)
            slots = np.arange(next_slot, next_slot+len(levels))
            leaves.extend((start, int(level)) for level in levels)
            next_slot += len(levels)
            return slots[inverse]
        middle = (start+stop)//2
        left = branch(start, middle); right = branch(middle, stop)
        unique, inverse = np.unique(np.column_stack((left, right)), axis=0, return_inverse=True)
        slots = np.arange(next_slot, next_slot+len(unique)); next_slot += len(unique)
        pairs.extend((int(slot), int(a), int(b)) for slot, (a, b) in zip(slots, unique))
        return slots[inverse]
    # Recursive construction interleaves leaves and products. Keep explicit
    # leaf slots so every product refers only to previously constructed nodes.
    outputs = branch(0, rows.shape[1])
    occupied = {p[0] for p in pairs}
    leaf_slots = [i for i in range(next_slot) if i not in occupied]
    return (np.asarray(leaves, dtype=np.int64), np.asarray(leaf_slots, dtype=np.int64),
            np.asarray(pairs, dtype=np.int64).reshape(-1, 3), outputs, next_slot)


@njit(cache=True, nogil=True)
def _planned_values(tables, ids, leaves, leaf_slots, pairs, outputs, size):
    result = np.empty((len(ids), len(outputs)))
    work = np.empty(size)
    for sample in range(len(ids)):
        for j in range(len(leaves)):
            mode, level = leaves[j]
            work[leaf_slots[j]] = tables[mode][ids[sample, mode], level]
        for j in range(len(pairs)):
            slot, left, right = pairs[j]
            work[slot] = work[left]*work[right]
        for j in range(len(outputs)):
            result[sample, j] = work[outputs[j]]
    return result


def _evaluate(tables, rows, ids, workers, plan=None):
    if not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError('between one and 32 product workers required')
    def evaluate(part):
        return (_weighted_product_values(tables, rows, part) if plan is None
                else _planned_values(tables, part, *plan))
    if workers == 1 or len(ids) < 2: return evaluate(ids)
    edges = np.linspace(0, len(ids), min(workers, len(ids))+1, dtype=int)
    result = np.empty((len(ids), len(rows)))
    def block(pair):
        start, stop = pair
        return start, stop, evaluate(ids[start:stop])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start, stop, value in pool.map(block, zip(edges[:-1], edges[1:])): result[start:stop] = value
    return result


def _indices(rows, sizes, label):
    a = np.asarray(rows)
    if (a.ndim != 2 or a.shape[1] != len(sizes) or a.dtype.kind not in 'iu'
            or np.any(a < 0) or np.any(a >= np.array(sizes)[None, :])):
        raise ValueError('bounded integer '+label+' required')
    return a


@njit(cache=True, nogil=True)
def _conditional_search(cdf, uniforms):
    """Row-wise right insertion, including exact cumulative-probability ties."""
    result = np.empty(len(uniforms), dtype=np.int64)
    for i in range(len(uniforms)):
        low = 0; high = cdf.shape[1]
        target = uniforms[i]*cdf[i, -1]
        while low < high:
            middle = (low+high)//2
            if cdf[i, middle] <= target: low = middle+1
            else: high = middle
        result[i] = min(low, cdf.shape[1]-1)
    return result


class BlockProductQuadrature:
    """Sample an orthonormal product space with an explicit mixture density.

    For a uniform mixture over every target product, weighted sample vectors
    have squared norm exactly equal to the basis dimension at every node.
    A smaller reference permits paired basis tests but loses this bound for
    added products; its sampling convergence must be checked independently.
    """
    def __init__(self, weighted_functions, configurations, *, grid_shapes=None, reference_configurations=None,
                 mixture_weights=None,
                 maximum_workspace_bytes=32*1024**3):
        tables = tuple(np.asarray(t) for t in weighted_functions)
        if not tables or any(t.ndim != 2 or not min(t.shape) or np.iscomplexobj(t)
                or not np.all(np.isfinite(t)) for t in tables):
            raise ValueError('finite real quadrature-weighted block functions required')
        rows = _indices(configurations, [t.shape[1] for t in tables], 'block configurations')
        if not len(rows) or len(np.unique(rows, axis=0)) != len(rows):
            raise ValueError('nonempty unique block configurations required')
        required = 3*sum(t.nbytes for t in tables)+24*len(rows)**2
        if required > maximum_workspace_bytes: raise MemoryError('block functions exceed workspace budget')
        for t in tables:
            if not np.allclose(t.T@t, np.eye(t.shape[1]), atol=2e-10, rtol=2e-10):
                raise ValueError('orthonormal weighted functions in each block required')
        self.tables = tuple(np.ascontiguousarray(t, dtype=float) for t in tables)
        shapes = tuple((len(t),) for t in tables) if grid_shapes is None else tuple(tuple(s) for s in grid_shapes)
        if (len(shapes) != len(tables) or any(not s or any(not isinstance(k, int) or k < 1 for k in s)
                or np.prod(s) != len(t) for s, t in zip(shapes, tables))):
            raise ValueError('tensor grid shapes must cover each block quadrature table exactly')
        self.grid_shapes = shapes; self.uniform_dimensions = 1+sum(map(len, shapes))
        self.rows = rows.copy(); self.maximum_workspace_bytes = maximum_workspace_bytes
        self.product_plan = _product_plan(self.rows)
        reference = rows if reference_configurations is None else _indices(
            reference_configurations, [t.shape[1] for t in tables], 'reference mixture configurations')
        if not len(reference) or len(np.unique(reference,axis=0))!=len(reference):
            raise ValueError('nonempty unique reference mixture required')
        self.reference_rows=reference.copy()
        self.mixture_weights=None
        if mixture_weights is not None:
            weights=np.asarray(mixture_weights)
            if (weights.shape!=(len(reference),) or np.iscomplexobj(weights) or not np.all(np.isfinite(weights))
                    or np.any(weights<=0)):
                raise ValueError('strictly positive finite reference mixture weights required')
            weights=weights/weights.max();weights=weights/weights.sum()
            if np.any(weights<=0):raise ValueError('mixture weights underflow during normalization')
            weights.setflags(write=False)
            self.mixture_weights=weights
        self.reference_prefix=len(reference) if np.array_equal(reference,rows[:len(reference)]) else None
        self.reference_plan=None if self.reference_prefix is not None else _product_plan(reference)
        weighted = []; marginals = []
        for i, t in enumerate(self.tables):
            counts = (np.bincount(reference[:, i], minlength=t.shape[1])/len(reference) if self.mixture_weights is None else
                      np.bincount(reference[:, i],weights=self.mixture_weights,minlength=t.shape[1]))
            p = t*t@counts
            weighted.append(np.ascontiguousarray(np.divide(t, np.sqrt(p)[:, None],
                            out=np.zeros_like(t), where=p[:, None] > 0)))
            marginals.append(p)
        self.weighted = tuple(weighted); self.marginals = tuple(marginals)

    def sample(self, uniforms):
        u = np.asarray(uniforms)
        if (u.ndim != 2 or u.shape[1] != self.uniform_dimensions or np.iscomplexobj(u)
                or not np.all(np.isfinite(u)) or np.any(u < 0) or np.any(u >= 1)):
            raise ValueError('joint block mixture requires uniforms in [0,1)')
        if self.mixture_weights is None:
            selected = self.reference_rows[np.minimum(len(self.reference_rows)-1, (len(self.reference_rows)*u[:, 0]).astype(int))]
        else:
            cdf=np.cumsum(self.mixture_weights);cdf[-1]=1.
            selected=self.reference_rows[np.searchsorted(cdf,u[:,0],side='right')]
        ids = np.empty((len(u), len(self.tables)), dtype=np.int64)
        offset = 1
        for i, (table, shape) in enumerate(zip(self.tables, self.grid_shapes)):
            for level in np.unique(selected[:, i]):
                mask = selected[:, i] == level
                probability = (table[:, level]**2).reshape(shape)
                coordinates = np.empty((int(mask.sum()), len(shape)), dtype=np.int64)
                draws = u[mask, offset:offset+len(shape)]
                for axis in range(len(shape)):
                    marginal = np.sum(probability, axis=tuple(range(axis+1, len(shape)))) if axis+1 < len(shape) else probability
                    cdf = np.cumsum(marginal, axis=-1)
                    if axis:
                        cdf = cdf[tuple(coordinates[:, j] for j in range(axis))]
                        if np.any(cdf[:, -1] <= 0): raise ArithmeticError('tensor conditional proposal lost positive mass')
                        coordinates[:, axis] = _conditional_search(cdf, draws[:, axis])
                    else:
                        if cdf[-1] <= 0: raise ArithmeticError('tensor conditional proposal lost positive mass')
                        coordinates[:, axis] = np.minimum(shape[axis]-1,
                            np.searchsorted(cdf, draws[:, axis]*cdf[-1], side='right'))
                ids[mask, i] = np.ravel_multi_index(tuple(coordinates.T), shape)
            offset += len(shape)
        return ids

    def sample_stratified(self, sample_power, *, seed):
        """Balance digitally shifted Sobol nets across mixture components.

        Each selected product receives the same power-of-two number of
        conditional samples. The total is bounded by 2**sample_power. The
        importance density is the existing joint mixture, unchanged. Keeping
        net index before component index preserves nested sample prefixes.
        Independent seeds define independent randomized quadrature replicas.
        """
        from scipy.stats import qmc
        if self.mixture_weights is not None:raise ValueError('equal component stratification requires a uniform mixture')
        if (not isinstance(sample_power, int) or not 0 <= sample_power <= 24
                or not isinstance(seed, int) or seed < 0):
            raise ValueError('bounded sample power and nonnegative integer seed required')
        count = len(self.reference_rows); per_component = (2**sample_power)//count
        if not per_component: raise ValueError('sample budget must cover every mixture component')
        local_power = per_component.bit_length()-1
        points = 2**local_power; dimensions = self.uniform_dimensions-1; bits = 52
        required = 24*points*count*self.uniform_dimensions+3*sum(t.nbytes for t in self.tables)
        if required > self.maximum_workspace_bytes:
            raise MemoryError('stratified mixture samples exceed workspace budget')
        net = qmc.Sobol(dimensions, scramble=False, bits=bits).random_base2(local_power)
        integers = (net*2**bits).astype(np.uint64)
        shifts = np.random.default_rng(seed).integers(0, 2**bits, size=(count, dimensions), dtype=np.uint64)
        uniforms = np.empty((points, count, self.uniform_dimensions))
        uniforms[:, :, 0] = (np.arange(count)+.5)/count
        for block in range(count):
            uniforms[:, block, 1:] = np.bitwise_xor(integers, shifts[block])/2**bits
        return self.sample(uniforms.reshape(-1, self.uniform_dimensions))

    def values(self, indices, *, workers=1):
        ids = _indices(indices, [len(t) for t in self.tables], 'block quadrature nodes')
        b = _evaluate(self.weighted, self.rows, ids, workers, self.product_plan)
        reference = b[:,:self.reference_prefix] if self.reference_prefix is not None else _evaluate(
            self.weighted,self.reference_rows,ids,workers,self.reference_plan)
        density = (np.einsum('ij,ij->i', reference, reference)/len(self.reference_rows) if self.mixture_weights is None else
                   np.einsum('ij,j,ij->i',reference,self.mixture_weights,reference))
        if np.any(density <= 0) or not np.all(np.isfinite(density)):
            raise ValueError('sample is outside the joint block mixture support')
        b /= np.sqrt(density)[:, None]
        return b

    def project(self, indices, residual, *, workers=1, sample_batch_size=16384,
                symmetric_projection=None):
        """Project all signed residual samples; choose SYRK for >=512 products.

        The explicit switch permits platform-specific timing comparisons.
        Neither path approximates or screens the operator.
        """
        if symmetric_projection is None: symmetric_projection = len(self.rows) >= 512
        ids = _indices(indices, [len(t) for t in self.tables], 'block quadrature nodes')
        v = np.asarray(residual)
        if (v.shape != (len(ids),) or not len(v) or np.iscomplexobj(v) or not np.all(np.isfinite(v))
                or not isinstance(sample_batch_size, int) or sample_batch_size < 1):
            raise ValueError('finite real residual and positive sample batch required')
        required = 3*sum(t.nbytes for t in self.tables)+24*min(len(v), sample_batch_size)*len(self.rows)+24*len(self.rows)**2
        if self.reference_plan is not None: required += 16*min(len(v),sample_batch_size)*len(self.reference_rows)
        if required > self.maximum_workspace_bytes: raise MemoryError('block projection exceeds workspace budget')
        matrix = np.zeros((len(self.rows),)*2, order='F'); gram = np.zeros(len(self.rows))
        for start in range(0, len(v), sample_batch_size):
            stop = min(len(v), start+sample_batch_size); b = self.values(ids[start:stop], workers=workers)
            if symmetric_projection:
                values = v[start:stop]
                # Integrate both signs; a negative residual is never clipped.
                # SYRK computes only one triangle of this symmetric operator.
                for positive in (True, False):
                    mask = values > 0 if positive else values < 0
                    if np.any(mask):
                        scaled = np.sqrt(abs(values[mask]))[:, None]*b[mask]
                        matrix = dsyrk(1. if positive else -1., scaled.T,
                            beta=1., c=matrix, lower=1, overwrite_c=1)
            else:
                matrix += b.T@(v[start:stop, None]*b)
            gram += np.einsum('ij,ij->j', b, b)
        if symmetric_projection:
            matrix = np.tril(matrix)+np.tril(matrix, -1).T
        return matrix/len(v), gram/len(v)

    def residual_operator(self,indices,residual,*,base=None,workers=1,sample_batch_size=16384):
        """Cache weighted sample vectors for repeated exact finite-rule actions.

        Useful for a few extremal roots: avoids constructing the dense
        covariance matrix. The explicit workspace budget must cover the full
        cache. The integration rule and every signed residual are unchanged.
        """
        ids=_indices(indices,[len(t) for t in self.tables],'block quadrature nodes')
        v=np.asarray(residual)
        if (v.shape!=(len(ids),) or not len(v) or np.iscomplexobj(v) or not np.all(np.isfinite(v))
                or not isinstance(sample_batch_size,int) or sample_batch_size<1):
            raise ValueError('finite real residual and positive cache batch required')
        required=(8*len(v)*len(self.rows)+24*min(len(v),sample_batch_size)*len(self.rows)
                  +32*len(self.rows)**2+3*sum(t.nbytes for t in self.tables))
        if self.reference_plan is not None: required += 16*min(len(v),sample_batch_size)*len(self.reference_rows)
        if required>self.maximum_workspace_bytes:raise MemoryError('sampled operator cache exceeds workspace budget')
        if base is not None:
            from .operators import _validate_hamiltonian
            _validate_hamiltonian(base)
            if base.shape!=(len(self.rows),)*2:raise ValueError('base Hamiltonian shape differs')
        functions=np.empty((len(v),len(self.rows)))
        gram=np.zeros(len(self.rows))
        for start in range(0,len(v),sample_batch_size):
            stop=min(len(v),start+sample_batch_size)
            functions[start:stop]=self.values(ids[start:stop],workers=workers)
            gram+=np.einsum('ij,ij->j',functions[start:stop],functions[start:stop])
        return _SampledResidualOperator(functions,v,base,gram/len(v),self.maximum_workspace_bytes-required)


class _SampledResidualOperator(LinearOperator):
    def __init__(self,functions,residual,base,gram,action_budget):
        self.functions=functions;self.functions.setflags(write=False)
        self.weights=np.array(residual,dtype=float)/len(residual);self.weights.setflags(write=False)
        self.base=None if base is None else aslinearoperator(base)
        self.action_budget=action_budget
        self.gram_diagonal=gram;self.statistics=dict(sample_vectors_bytes=functions.nbytes,applications=0,
            samples=len(residual),dense_covariance_constructed=False)
        super().__init__(dtype=np.result_type(float,self.base.dtype if self.base is not None else float),
                         shape=(functions.shape[1],)*2)

    def _matmat(self,x):
        x=np.asarray(x)
        if 24*len(self.weights)*x.shape[1]+16*self.shape[0]*x.shape[1]>self.action_budget:
            raise MemoryError('sampled operator action exceeds workspace budget')
        if not np.all(np.isfinite(x)):raise ValueError('finite operator vectors required')
        self.statistics['applications']+=1
        result=self.functions.T@(self.weights[:,None]*(self.functions@x))
        if self.base is not None:result+=self.base.matmat(x)
        return result

    def _matvec(self,x):return self._matmat(np.asarray(x).reshape(-1,1))[:,0]

    def _adjoint(self):return self


def contract_block_overlaps(overlap_tables, initial_configurations, coefficients, final_configurations,
                            *, workers=1, maximum_workspace_bytes=128*1024**2):
    """Contract real block-overlap tables and arbitrary complex source columns."""
    tables = tuple(np.asarray(t) for t in overlap_tables)
    if not tables or any(t.ndim != 2 or np.iscomplexobj(t) or not np.all(np.isfinite(t)) for t in tables):
        raise ValueError('finite real block overlap tables required')
    left = _indices(initial_configurations, [t.shape[1] for t in tables], 'initial configurations')
    right = _indices(final_configurations, [t.shape[0] for t in tables], 'final configurations')
    c = np.asarray(coefficients)
    if c.ndim != 2 or c.shape[0] != len(left) or not np.all(np.isfinite(c)):
        raise ValueError('finite source coefficient columns required')
    if 24*len(left)*len(right)+sum(t.nbytes for t in tables) > maximum_workspace_bytes:
        raise MemoryError('block overlap contraction exceeds workspace budget')
    return _evaluate(tuple(np.ascontiguousarray(t, dtype=float) for t in tables), left, right,
                     workers, _product_plan(left))@c
