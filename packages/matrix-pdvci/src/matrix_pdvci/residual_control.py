"""Exactly integrated polynomial controls for a separately sampled full PES.

The fitted polynomial is a variance control, never a replacement potential.
Its coefficients must be frozen from independent pilot samples before the
production residual is projected. All orders of the original PES remain in
that residual. Modal pair projection stays with the resident operator owner.
"""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, combinations_with_replacement, permutations
import numpy as np
from numba import njit
from .tabulated_pairs import project_modal_pairs, project_modal_triple_products, project_modal_pair_products


@njit(cache=True, nogil=True)
def _cubic_values_rows(x, indices, coefficients):
    result = np.zeros(len(x))
    for row in range(len(x)):
        value = 0.
        for term in range(len(coefficients)):
            i, j, k = indices[term]
            value += coefficients[term]*x[row, i]*x[row, j]*x[row, k]
        result[row] = value
    return result


@dataclass(frozen=True)
class QuadraticResidualControl:
    center: np.ndarray
    scale: np.ndarray
    constant: float
    linear: np.ndarray
    quadratic: np.ndarray

    def __post_init__(self):
        c, s, l, q = map(np.asarray, (self.center, self.scale, self.linear, self.quadratic))
        if (c.ndim != 1 or not len(c) or s.shape != c.shape or l.shape != c.shape
                or q.shape != (len(c), len(c)) or np.any(s <= 0)
                or any(np.iscomplexobj(v) or not np.all(np.isfinite(v)) for v in (c, s, l, q))
                or np.iscomplexobj(self.constant) or not np.isfinite(self.constant)
                or not np.allclose(q, q.T, atol=1e-12, rtol=1e-12)):
            raise ValueError('finite real symmetric quadratic control with positive scales required')
        for name, value in zip(('center', 'scale', 'linear', 'quadratic'), (c, s, l, q)):
            saved = np.array(value, dtype=float, copy=True); saved.setflags(write=False)
            object.__setattr__(self, name, saved)
        object.__setattr__(self, 'constant', float(self.constant))

    def values(self, coordinates):
        z = np.asarray(coordinates)
        if (z.ndim != 2 or z.shape[1] != len(self.center) or np.iscomplexobj(z)
                or not np.all(np.isfinite(z))):
            raise ValueError('finite real control coordinates required')
        x = (z-self.center)/self.scale
        return self.constant+x@self.linear+.5*np.einsum('ni,ij,nj->n', x, self.quadratic, x)

    def project(self, modals, axis, occupations, *, maximum_workspace_bytes=128*1024**2):
        u, a = np.asarray(modals), np.asarray(axis)
        if (u.ndim != 3 or u.shape[:2] != (len(self.center), len(a))
                or a.ndim != 1 or np.iscomplexobj(a) or not np.all(np.isfinite(a))):
            raise ValueError('shared finite DVR axis and modal functions required')
        x = (a[None, :]-self.center[:, None])/self.scale[:, None]
        first = np.einsum('mga,mg,mgb->mab', u, x, u)
        second = np.einsum('mga,mg,mgb->mab', u, x*x, u)
        one = self.linear[:, None, None]*first+.5*np.diag(self.quadratic)[:, None, None]*second
        supports = np.array(list(combinations(range(len(u)), 2)), dtype=int).reshape(-1, 2)
        pairs = np.array([self.quadratic[i, j]*np.einsum('ac,bd->acbd', first[i], first[j])
                          for i, j in supports]).reshape((len(supports),)+(u.shape[2],)*4)
        return project_modal_pairs(one, supports, pairs, occupations, constant=self.constant,
                                   maximum_workspace_bytes=maximum_workspace_bytes)

    def project_blocks(self, weighted_functions, coordinates, occupations, *,
                       maximum_workspace_bytes=128*1024**2):
        """Integrate a quadratic control in arbitrary orthonormal coupled blocks.

        Each coordinate table has shape (grid nodes, physical coordinates in
        that block). Their concatenation defines the control's coordinate
        order. Products within a coupled block use direct moments, never a
        product of truncated coordinate matrices. No four-index tensors.
        """
        if type(self) is not QuadraticResidualControl:
            raise ValueError('this block projector requires a quadratic control')
        tables = tuple(np.asarray(u) for u in weighted_functions)
        axes = tuple(np.asarray(x) for x in coordinates)
        if (not tables or len(tables) != len(axes) or any(
                u.ndim != 2 or x.ndim != 2 or len(x) != len(u) or not min(u.shape) or not x.shape[1]
                or np.iscomplexobj(u) or np.iscomplexobj(x)
                or not np.all(np.isfinite(u)) or not np.all(np.isfinite(x))
                or not np.allclose(u.T@u,np.eye(u.shape[1]),atol=2e-10,rtol=2e-10)
                for u,x in zip(tables,axes)) or sum(x.shape[1] for x in axes) != len(self.center)):
            raise ValueError('orthonormal real block functions and complete coordinate tables required')
        dimension = max(u.shape[1] for u in tables); count = len(tables)
        required = (32*count*dimension**2+32*len(occupations)**2+8*max(u.size for u in tables)
                    +8*sum(x.shape[1]*u.shape[1]**2 for u,x in zip(tables,axes)))
        if required > maximum_workspace_bytes: raise MemoryError('quadratic block control exceeds workspace')
        one = np.zeros((count,dimension,dimension)); first = []; offset = 0; starts = []
        for block,(u,q) in enumerate(zip(tables,axes)):
            starts.append(offset); x = (q-self.center[offset:offset+q.shape[1]])/self.scale[offset:offset+q.shape[1]]
            moment = [u.T@(x[:,i,None]*u) for i in range(q.shape[1])]; first.append(moment)
            local = np.zeros((u.shape[1],)*2)
            for i in range(q.shape[1]):
                local += self.linear[offset+i]*moment[i]
                for j in range(i,q.shape[1]):
                    coefficient = self.quadratic[offset+i,offset+j]*(.5 if i==j else 1.)
                    local += coefficient*(u.T@((x[:,i]*x[:,j])[:,None]*u))
            one[block,:len(local),:len(local)] = local; offset += q.shape[1]
        rows = np.asarray(occupations)
        if (rows.ndim != 2 or rows.shape[1] != count or rows.dtype.kind not in 'iu'
                or np.any(rows < 0) or any(np.any(rows[:,i] >= u.shape[1]) for i,u in enumerate(tables))):
            raise ValueError('bounded block configurations required')
        empty = np.empty((0,)+(dimension,)*4)
        result = project_modal_pairs(one,np.empty((0,2),dtype=int),empty,rows,constant=self.constant,
                                    maximum_workspace_bytes=maximum_workspace_bytes)
        factors = np.zeros_like(one); coupling = np.zeros((count,count))
        for i,moment in enumerate(first): factors[i,:len(moment[0]),:len(moment[0])] = moment[0]
        for i in range(count):
            for j in range(i+1,count): coupling[i,j] = coupling[j,i] = self.quadratic[starts[i],starts[j]]
        result += project_modal_pair_products(factors,coupling,rows,maximum_workspace_bytes=maximum_workspace_bytes)
        # Extra coordinates couple to all first-coordinate partners. Pairs of
        # extra coordinates are visited only from the lower block index.
        for i,moment in enumerate(first):
            for a in range(1,len(moment)):
                for b in range(max(map(len,first))):
                    factors[:] = 0.; coupling[:] = 0.
                    factors[i,:len(moment[a]),:len(moment[a])] = moment[a]
                    for j,other in enumerate(first):
                        if j == i or b >= len(other) or (b and j < i): continue
                        factors[j,:len(other[b]),:len(other[b])] = other[b]
                        coupling[i,j] = coupling[j,i] = self.quadratic[starts[i]+a,starts[j]+b]
                    if np.any(coupling):
                        result += project_modal_pair_products(factors,coupling,rows,
                                                              maximum_workspace_bytes=maximum_workspace_bytes)
        return result


@dataclass(frozen=True)
class CubicResidualControl(QuadraticResidualControl):
    cubic: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        c = np.asarray(self.cubic)
        if (c.shape != (len(self.center),)*3 or np.iscomplexobj(c) or not np.all(np.isfinite(c))
                or not np.allclose(c, c.swapaxes(0, 1), atol=1e-12, rtol=1e-12)
                or not np.allclose(c, c.swapaxes(1, 2), atol=1e-12, rtol=1e-12)):
            raise ValueError('finite symmetric cubic coefficient tensor required')
        saved = np.array(c, dtype=float, copy=True); saved.setflags(write=False)
        object.__setattr__(self, 'cubic', saved)
        indices = np.array([key for key in combinations_with_replacement(range(len(c)), 3)
                            if c[key] != 0], dtype=np.int64).reshape(-1, 3)
        coefficients = np.array([c[tuple(key)] for key in indices])
        indices.setflags(write=False); coefficients.setflags(write=False)
        object.__setattr__(self, '_cubic_indices', indices)
        object.__setattr__(self, '_cubic_coefficients', coefficients)

    def values(self, coordinates, *, workers=1):
        if not isinstance(workers, int) or not 1 <= workers <= 32:
            raise ValueError('one to 32 polynomial workers required')
        result = super().values(coordinates)
        x = (np.asarray(coordinates)-self.center)/self.scale
        if workers > 1 and len(x):
            # Compile once before dispatch; workers share only immutable data.
            _cubic_values_rows(x[:0], self._cubic_indices, self._cubic_coefficients)
            chunks = np.array_split(x, min(workers, len(x)))
            with ThreadPoolExecutor(max_workers=min(workers, len(x))) as pool:
                values = list(pool.map(lambda rows: _cubic_values_rows(
                    rows, self._cubic_indices, self._cubic_coefficients), chunks))
            return result+np.concatenate(values)
        for i, j, k in combinations_with_replacement(range(len(self.center)), 3):
            result += self.cubic[i, j, k]*x[:, i]*x[:, j]*x[:, k]
        return result

    def project_blocks(self, weighted_functions, coordinates, occupations, *,
                       maximum_workspace_bytes=128*1024**2):
        """Integrate a cubic control exactly in arbitrary coupled blocks."""
        from .block_polynomial import project_block_monomials
        powers = []; coefficients = []; n = len(self.center)
        def append(indices, value):
            if value != 0:
                powers.append(np.bincount(indices, minlength=n)); coefficients.append(value)
        append([], self.constant)
        for i in range(n):
            append([i], self.linear[i])
            for j in range(i, n):
                append([i, j], self.quadratic[i, j]*(.5 if i == j else 1.))
        for indices in combinations_with_replacement(range(n), 3):
            append(indices, self.cubic[indices])
        offset = 0; axes = []
        for q in coordinates:
            q = np.asarray(q)
            if q.ndim != 2: raise ValueError('two-dimensional block coordinates required')
            axes.append((q-self.center[offset:offset+q.shape[1]])/self.scale[offset:offset+q.shape[1]])
            offset += q.shape[1]
        if offset != n: raise ValueError('complete control coordinates required')
        return project_block_monomials(weighted_functions, axes, occupations,
            np.array(powers, dtype=np.int64).reshape(-1, n), np.array(coefficients),
            maximum_workspace_bytes=maximum_workspace_bytes)

    def project(self, modals, axis, occupations, *, maximum_workspace_bytes=128*1024**2):
        result = super().project(modals, axis, occupations, maximum_workspace_bytes=maximum_workspace_bytes)
        u, a = np.asarray(modals), np.asarray(axis)
        x = (a[None, :]-self.center[:, None])/self.scale[:, None]
        moments = [np.einsum('mga,mg,mgb->mab', u, x**power, u) for power in (1, 2, 3)]
        one = np.zeros_like(moments[0]); supports = list(combinations(range(len(u)), 2))
        pair_ids = {key: i for i, key in enumerate(supports)}
        pairs = np.zeros((len(supports),)+(u.shape[2],)*4)
        distinct = np.zeros_like(self.cubic)
        for key in combinations_with_replacement(range(len(u)), 3):
            i, j, k = key; c = self.cubic[key]
            if i == k:
                one[i] += c*moments[2][i]
            elif i == j:
                pairs[pair_ids[i, k]] += c*np.einsum('ac,bd->acbd', moments[1][i], moments[0][k])
            elif j == k:
                pairs[pair_ids[i, j]] += c*np.einsum('ac,bd->acbd', moments[0][i], moments[1][j])
            else:
                for order in permutations(key): distinct[order] = c
        result += project_modal_pairs(one, np.array(supports, dtype=int).reshape(-1, 2), pairs, occupations,
                                      maximum_workspace_bytes=maximum_workspace_bytes)
        result += project_modal_triple_products(moments[0], distinct, occupations,
                                                maximum_workspace_bytes=maximum_workspace_bytes)
        return result


def fit_residual_polynomial_control(coordinates, values, *, degree=2, maximum_workspace_bytes=128*1024**2):
    """Fit an independent pilot; rank deficiency is an explicit failure.

    Standardization and QR/SVD least squares avoid fitting through normal
    equations. No derivative, electronic point, or asymptotic PES term changes.
    """
    q, v = np.asarray(coordinates), np.asarray(values)
    if (q.ndim != 2 or not q.shape[1] or v.shape != (len(q),)
            or any(np.iscomplexobj(a) or not np.all(np.isfinite(a)) for a in (q, v))):
        raise ValueError('finite real independent pilot coordinates and values required')
    if degree not in (2, 3):
        raise ValueError('residual control degree must be two or three')
    n = q.shape[1]; triples = list(combinations_with_replacement(range(n), 3)) if degree == 3 else []
    terms = 1+2*n+n*(n-1)//2+len(triples)
    if len(q) < terms:
        raise ValueError('pilot has fewer samples than polynomial coefficients')
    if 32*len(q)*terms > maximum_workspace_bytes:
        raise MemoryError('polynomial pilot exceeds explicit workspace budget')
    center = q.mean(axis=0); scale = q.std(axis=0)
    if np.any(scale < 1e-12):
        raise ValueError('pilot does not cover each coordinate')
    x = (q-center)/scale
    supports = list(combinations(range(n), 2))
    design = np.column_stack([np.ones(len(q)), x, x*x]+[x[:, i]*x[:, j] for i, j in supports]
                             +[x[:, i]*x[:, j]*x[:, k] for i, j, k in triples])
    from scipy.linalg import lstsq
    coefficients, _, rank, _ = lstsq(design, v, cond=1e-12, lapack_driver='gelsy', check_finite=False)
    if rank != terms:
        raise ValueError('polynomial pilot is rank deficient')
    quadratic = np.diag(2*coefficients[1+n:1+2*n])
    for (i, j), coefficient in zip(supports, coefficients[1+2*n:1+2*n+len(supports)]):
        quadratic[i, j] = quadratic[j, i] = coefficient
    if degree == 3:
        cubic = np.zeros((n,)*3)
        for key, coefficient in zip(triples, coefficients[1+2*n+len(supports):]):
            for order in permutations(key): cubic[order] = coefficient
        return CubicResidualControl(center, scale, float(coefficients[0]), coefficients[1:1+n], quadratic, cubic)
    return QuadraticResidualControl(center, scale, float(coefficients[0]),
                                    coefficients[1:1+n], quadratic)


def fit_quadratic_residual_control(coordinates, values, *, maximum_workspace_bytes=128*1024**2):
    return fit_residual_polynomial_control(coordinates, values, degree=2,
                                           maximum_workspace_bytes=maximum_workspace_bytes)
